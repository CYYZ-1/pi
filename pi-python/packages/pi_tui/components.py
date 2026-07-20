"""TUI components for building terminal interfaces.

Provides a component-based UI framework with:
- Text display
- Input/Editor
- Markdown rendering
- Loading indicators
- Selection lists
- Layout containers
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

from pi_tui.terminal import Terminal, Ansi


@dataclass
class Theme:
    """Color theme for TUI components."""
    primary: str = Ansi.CYAN
    secondary: str = Ansi.BRIGHT_BLACK
    success: str = Ansi.GREEN
    error: str = Ansi.RED
    warning: str = Ansi.YELLOW
    text: str = Ansi.WHITE
    dim_text: str = Ansi.BRIGHT_BLACK
    background: str = ""
    accent: str = Ansi.MAGENTA


DEFAULT_THEME = Theme()


class Component(ABC):
    """Base component interface."""

    def __init__(self) -> None:
        self.focused: bool = False
        self.theme: Theme = DEFAULT_THEME
        self._on_key: Callable[[str], bool] | None = None

    @abstractmethod
    def render(self, width: int) -> list[str]:
        """Render the component to a list of lines."""
        ...

    @property
    def height(self) -> int:
        """Estimated height of the component."""
        return 1

    def handle_key(self, key: str) -> bool:
        """Handle a key press. Return True if consumed."""
        if self._on_key:
            return self._on_key(key)
        return False


class Text(Component):
    """Simple text display component."""

    def __init__(self, text: str = "", style: str = "", theme: Theme | None = None) -> None:
        super().__init__()
        self.text = text
        self.style = style
        if theme:
            self.theme = theme

    def render(self, width: int) -> list[str]:
        # Word-wrap the text
        lines: list[str] = []
        for paragraph in self.text.split("\n"):
            if not paragraph:
                lines.append("")
                continue
            while len(paragraph) > width:
                # Find a good break point
                break_at = width
                for i in range(width, 0, -1):
                    if paragraph[i - 1] in (" ", "\t", "-", ","):
                        break_at = i
                        break
                lines.append(paragraph[:break_at].rstrip())
                paragraph = paragraph[break_at:].lstrip()
            lines.append(paragraph)

        if self.style:
            return [f"{self.style}{line}{Ansi.RESET}" for line in lines]
        return lines

    @property
    def height(self) -> int:
        return max(1, len(self.render(80)))


class TruncatedText(Component):
    """Text that truncates to fit width."""

    def __init__(self, text: str = "", style: str = "", theme: Theme | None = None) -> None:
        super().__init__()
        self.text = text
        self.style = style
        if theme:
            self.theme = theme

    def render(self, width: int) -> list[str]:
        line = self.text
        if len(line) > width - 3:
            line = line[:width - 3] + "..."
        if self.style:
            return [f"{self.style}{line}{Ansi.RESET}"]
        return [line]


class Input(Component):
    """Single-line input component."""

    def __init__(self, prompt: str = "> ", theme: Theme | None = None) -> None:
        super().__init__()
        self.prompt = prompt
        self.value = ""
        self.cursor_pos = 0
        self.on_submit: Callable[[str], None] | None = None
        if theme:
            self.theme = theme

    def render(self, width: int) -> list[str]:
        prompt_style = self.theme.primary
        return [f"{prompt_style}{self.prompt}{Ansi.RESET}{self.value}"]

    def handle_key(self, key: str) -> bool:
        if key == "\r" or key == "\n":
            if self.on_submit:
                self.on_submit(self.value)
            self.value = ""
            self.cursor_pos = 0
            return True
        elif key == "\x7f" or key == "\x08":  # Backspace
            if self.cursor_pos > 0:
                self.value = self.value[:self.cursor_pos - 1] + self.value[self.cursor_pos:]
                self.cursor_pos -= 1
            return True
        elif len(key) == 1 and key.isprintable():
            self.value = self.value[:self.cursor_pos] + key + self.value[self.cursor_pos:]
            self.cursor_pos += 1
            return True
        return False


class Editor(Component):
    """Multi-line editor component with basic editing support."""

    def __init__(self, prompt: str = "> ", theme: Theme | None = None) -> None:
        super().__init__()
        self.prompt = prompt
        self.lines: list[str] = [""]
        self.cursor_row = 0
        self.cursor_col = 0
        self.on_submit: Callable[[str], None] | None = None
        if theme:
            self.theme = theme

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def render(self, width: int) -> list[str]:
        rendered = []
        prompt_style = self.theme.primary
        for i, line in enumerate(self.lines):
            prefix = f"{prompt_style}{self.prompt}{Ansi.RESET}" if i == 0 else " " * len(self.prompt)
            rendered.append(f"{prefix}{line}")
        return rendered

    @property
    def height(self) -> int:
        return len(self.lines)

    def handle_key(self, key: str) -> bool:
        if key == "\r" or key == "\n":
            # If shift+enter (or just enter for single-line submit)
            if self.on_submit and len(self.lines) == 1:
                self.on_submit(self.text)
                self.lines = [""]
                self.cursor_row = 0
                self.cursor_col = 0
                return True
            # Insert new line
            current = self.lines[self.cursor_row]
            self.lines[self.cursor_row] = current[:self.cursor_col]
            self.lines.insert(self.cursor_row + 1, current[self.cursor_col:])
            self.cursor_row += 1
            self.cursor_col = 0
            return True
        elif key == "\x7f" or key == "\x08":
            if self.cursor_col > 0:
                line = self.lines[self.cursor_row]
                self.lines[self.cursor_row] = line[:self.cursor_col - 1] + line[self.cursor_col:]
                self.cursor_col -= 1
            elif self.cursor_row > 0:
                prev = self.lines[self.cursor_row - 1]
                curr = self.lines[self.cursor_row]
                self.lines[self.cursor_row - 1] = prev + curr
                self.lines.pop(self.cursor_row)
                self.cursor_row -= 1
                self.cursor_col = len(prev)
            return True
        elif len(key) == 1 and key.isprintable():
            line = self.lines[self.cursor_row]
            self.lines[self.cursor_row] = line[:self.cursor_col] + key + line[self.cursor_col:]
            self.cursor_col += 1
            return True
        return False


class Markdown(Component):
    """Simple Markdown rendering component."""

    def __init__(self, text: str = "", theme: Theme | None = None) -> None:
        super().__init__()
        self.text = text
        if theme:
            self.theme = theme

    def render(self, width: int) -> list[str]:
        lines: list[str] = []
        for line in self.text.split("\n"):
            if line.startswith("# "):
                lines.append(f"{Ansi.BOLD}{self.theme.primary}{line}{Ansi.RESET}")
            elif line.startswith("## "):
                lines.append(f"{Ansi.BOLD}{line[3:]}{Ansi.RESET}")
            elif line.startswith("### "):
                lines.append(f"{Ansi.BOLD}{Ansi.DIM}{line[4:]}{Ansi.RESET}")
            elif line.startswith("- ") or line.startswith("* "):
                lines.append(f"  {self.theme.accent}•{Ansi.RESET} {line[2:]}")
            elif line.startswith("```"):
                lines.append(f"{Ansi.DIM}{line}{Ansi.RESET}")
            elif line.startswith("> "):
                lines.append(f"{Ansi.DIM}│ {line[2:]}{Ansi.RESET}")
            elif line.startswith("**") and line.endswith("**"):
                lines.append(f"{Ansi.BOLD}{line[2:-2]}{Ansi.RESET}")
            else:
                lines.append(line)
        return lines

    @property
    def height(self) -> int:
        return max(1, len(self.render(80)))


class Loader(Component):
    """Loading indicator component."""

    FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def __init__(self, text: str = "Loading", theme: Theme | None = None) -> None:
        super().__init__()
        self.text = text
        self.frame = 0
        if theme:
            self.theme = theme

    def tick(self) -> None:
        """Advance the animation frame."""
        self.frame = (self.frame + 1) % len(self.FRAMES)

    def render(self, width: int) -> list[str]:
        spinner = self.FRAMES[self.frame]
        return [f"{self.theme.primary}{spinner}{Ansi.RESET} {self.text}"]


class SelectList(Component):
    """Selectable list component."""

    def __init__(self, items: list[str] | None = None, theme: Theme | None = None) -> None:
        super().__init__()
        self.items = items or []
        self.selected = 0
        self.on_select: Callable[[int, str], None] | None = None
        if theme:
            self.theme = theme

    def render(self, width: int) -> list[str]:
        lines: list[str] = []
        for i, item in enumerate(self.items):
            if i == self.selected:
                lines.append(f"{self.theme.primary}{Ansi.BOLD}❯ {item}{Ansi.RESET}")
            else:
                lines.append(f"  {self.theme.dim_text}{Ansi.DIM}{item}{Ansi.RESET}")
        return lines

    @property
    def height(self) -> int:
        return len(self.items)

    def handle_key(self, key: str) -> bool:
        if key == "\x1b[A" or key == "k":  # Up
            self.selected = max(0, self.selected - 1)
            return True
        elif key == "\x1b[B" or key == "j":  # Down
            self.selected = min(len(self.items) - 1, self.selected + 1)
            return True
        elif key == "\r" or key == "\n":
            if self.on_select and self.items:
                self.on_select(self.selected, self.items[self.selected])
            return True
        return False


class Box(Component):
    """Box container with border."""

    def __init__(self, child: Component | None = None, title: str = "", theme: Theme | None = None) -> None:
        super().__init__()
        self.child = child
        self.title = title
        if theme:
            self.theme = theme

    def render(self, width: int) -> list[str]:
        inner_width = width - 2
        lines: list[str] = []

        # Top border
        if self.title:
            title_str = f" {self.title} "
            title_len = len(self.title) + 2
            border = "─" * ((inner_width - title_len) // 2) + title_str + "─" * ((inner_width - title_len + 1) // 2)
        else:
            border = "─" * inner_width
        lines.append(f"┌{border}┐")

        # Content
        if self.child:
            child_lines = self.child.render(inner_width)
            for line in child_lines:
                # Truncate or pad
                if len(line) > inner_width:
                    line = line[:inner_width]
                lines.append(f"│{line}{' ' * (inner_width - len(line))}│")
        else:
            lines.append(f"│{' ' * inner_width}│")

        # Bottom border
        lines.append(f"└{'─' * inner_width}┘")
        return lines

    @property
    def height(self) -> int:
        child_h = self.child.height if self.child else 0
        return child_h + 2  # borders


class Container(Component):
    """Vertical container for multiple components."""

    def __init__(self, children: list[Component] | None = None, theme: Theme | None = None) -> None:
        super().__init__()
        self.children = children or []
        if theme:
            self.theme = theme

    def add_child(self, child: Component) -> None:
        self.children.append(child)

    def remove_child(self, child: Component) -> None:
        self.children.remove(child)

    def render(self, width: int) -> list[str]:
        lines: list[str] = []
        for child in self.children:
            lines.extend(child.render(width))
        return lines

    @property
    def height(self) -> int:
        return sum(c.height for c in self.children)


class Spacer(Component):
    """Empty spacer component."""

    def __init__(self, height: int = 1) -> None:
        super().__init__()
        self._height = height

    def render(self, width: int) -> list[str]:
        return [""] * self._height

    @property
    def height(self) -> int:
        return self._height
