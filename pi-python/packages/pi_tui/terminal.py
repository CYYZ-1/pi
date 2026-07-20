"""Terminal abstraction layer.

Provides a cross-platform terminal interface with:
- Raw mode support
- ANSI escape sequence helpers
- Terminal size detection
- Synchronized output (CSI 2026)
"""

from __future__ import annotations

import os
import sys
import shutil
from dataclasses import dataclass
from typing import Any


@dataclass
class TerminalSize:
    """Terminal dimensions."""
    columns: int = 80
    rows: int = 24


class Terminal:
    """Abstract terminal interface."""

    def __init__(self) -> None:
        self._raw_mode = False
        self._size = TerminalSize()
        self._update_size()

    def _update_size(self) -> None:
        """Update terminal size from the actual terminal."""
        try:
            size = shutil.get_terminal_size()
            self._size = TerminalSize(columns=size.columns, rows=size.lines)
        except Exception:
            self._size = TerminalSize()

    @property
    def size(self) -> TerminalSize:
        """Get current terminal size."""
        self._update_size()
        return self._size

    @property
    def width(self) -> int:
        return self.size.columns

    @property
    def height(self) -> int:
        return self.size.rows

    def write(self, text: str) -> None:
        """Write text to the terminal."""
        sys.stdout.write(text)
        sys.stdout.flush()

    def write_line(self, text: str = "") -> None:
        """Write a line to the terminal."""
        self.write(text + "\n")

    def enter_raw_mode(self) -> None:
        """Enter raw mode for keyboard input."""
        if self._raw_mode:
            return
        try:
            import tty
            tty.setcbreak(sys.stdin.fileno())
            self._raw_mode = True
        except Exception:
            pass

    def leave_raw_mode(self) -> None:
        """Leave raw mode."""
        if not self._raw_mode:
            return
        try:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old_settings)
            self._raw_mode = False
        except Exception:
            pass

    def clear_screen(self) -> None:
        """Clear the terminal screen."""
        self.write("\033[2J\033[H")

    def move_cursor(self, row: int, col: int) -> None:
        """Move cursor to position (1-based)."""
        self.write(f"\033[{row};{col}H")

    def hide_cursor(self) -> None:
        """Hide the cursor."""
        self.write("\033[?25l")

    def show_cursor(self) -> None:
        """Show the cursor."""
        self.write("\033[?25h")

    def begin_synchronized_output(self) -> None:
        """Begin synchronized output (CSI 2026)."""
        self.write("\033[?2026h")

    def end_synchronized_output(self) -> None:
        """End synchronized output (CSI 2026)."""
        self.write("\033[?2026l")

    def enter_alternate_screen(self) -> None:
        """Switch to alternate screen buffer."""
        self.write("\033[?1049h")

    def leave_alternate_screen(self) -> None:
        """Switch back to main screen buffer."""
        self.write("\033[?1049l")

    def set_title(self, title: str) -> None:
        """Set terminal window title."""
        self.write(f"\033]0;{title}\007")

    def scroll_up(self, lines: int = 1) -> None:
        """Scroll the terminal up."""
        self.write(f"\033[{lines}S")

    def erase_line(self) -> None:
        """Erase the current line."""
        self.write("\033[2K\r")

    def supports_color(self) -> bool:
        """Check if the terminal supports color."""
        return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

    def supports_synchronized_output(self) -> bool:
        """Check if the terminal supports synchronized output (CSI 2026)."""
        term = os.environ.get("TERM_PROGRAM", "")
        return term in ("iTerm.app", "WezTerm", "kitty", "ghostty")


class ProcessTerminal(Terminal):
    """Terminal connected to a real process (stdin/stdout)."""

    def __init__(self) -> None:
        super().__init__()
        self._old_settings: Any = None
        try:
            import termios
            self._old_settings = termios.tcgetattr(sys.stdin.fileno())
        except Exception:
            pass

    def enter_raw_mode(self) -> None:
        if self._raw_mode:
            return
        try:
            import termios, tty
            self._old_settings = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
            self._raw_mode = True
        except Exception:
            pass

    def leave_raw_mode(self) -> None:
        if not self._raw_mode:
            return
        try:
            import termios
            if self._old_settings:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old_settings)
            self._raw_mode = False
        except Exception:
            pass


# ─── ANSI Helpers ────────────────────────────────────────────────────────────

class Ansi:
    """ANSI escape sequence helpers."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ITALIC = "\033[3m"
    UNDERLINE = "\033[4m"

    # Foreground colors
    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"

    # Bright foreground colors
    BRIGHT_BLACK = "\033[90m"
    BRIGHT_RED = "\033[91m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_YELLOW = "\033[93m"
    BRIGHT_BLUE = "\033[94m"
    BRIGHT_MAGENTA = "\033[95m"
    BRIGHT_CYAN = "\033[96m"
    BRIGHT_WHITE = "\033[97m"

    @staticmethod
    def rgb(r: int, g: int, b: int) -> str:
        """24-bit foreground color."""
        return f"\033[38;2;{r};{g};{b}m"

    @staticmethod
    def bg_rgb(r: int, g: int, b: int) -> str:
        """24-bit background color."""
        return f"\033[48;2;{r};{g};{b}m"

    @staticmethod
    def style(fg: str | None = None, bg: str | None = None, bold: bool = False, dim: bool = False, italic: bool = False) -> str:
        """Compose a style string."""
        parts = []
        if bold:
            parts.append(Ansi.BOLD)
        if dim:
            parts.append(Ansi.DIM)
        if italic:
            parts.append(Ansi.ITALIC)
        if fg:
            parts.append(fg)
        if bg:
            parts.append(bg)
        return "".join(parts)
