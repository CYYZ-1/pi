"""TUI - Main terminal UI container.

Manages components, rendering, and keyboard input for
interactive terminal applications.
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any, Callable

from pi_tui.terminal import Terminal, ProcessTerminal
from pi_tui.components import Component, Container, Editor


class TUI:
    """Main TUI container that manages components and rendering.

    Usage:
        terminal = ProcessTerminal()
        tui = TUI(terminal)
        tui.add_child(Text("Hello!"))
        tui.start()
    """

    def __init__(self, terminal: Terminal | None = None) -> None:
        self.terminal = terminal or Terminal()
        self._root = Container()
        self._focused: Component | None = None
        self._running = False
        self._input_listeners: list[Callable[[str], None]] = []
        self._on_debug: Callable[[], None] | None = None
        self._render_task: asyncio.Task | None = None
        self._input_task: asyncio.Task | None = None

    def add_child(self, component: Component) -> None:
        """Add a component to the root container."""
        self._root.add_child(component)

    def remove_child(self, component: Component) -> None:
        """Remove a component from the root container."""
        self._root.remove_child(component)

    def set_focus(self, component: Component | None) -> None:
        """Set the focused component."""
        if self._focused:
            self._focused.focused = False
        self._focused = component
        if component:
            component.focused = True

    def add_input_listener(self, listener: Callable[[str], None]) -> None:
        """Add a raw input listener."""
        self._input_listeners.append(listener)

    def request_render(self) -> None:
        """Request a re-render."""
        if self._running:
            self._render()

    def _render(self) -> None:
        """Render all components to the terminal."""
        width = self.terminal.width
        lines = self._root.render(width)

        # Use synchronized output if supported
        use_sync = self.terminal.supports_synchronized_output()
        if use_sync:
            self.terminal.begin_synchronized_output()

        # Move cursor to top and clear
        self.terminal.move_cursor(1, 1)

        # Render each line
        for i, line in enumerate(lines):
            if i >= self.terminal.height:
                break
            self.terminal.write(f"\033[2K{line}\n")

        # Clear remaining lines
        for i in range(len(lines), self.terminal.height):
            self.terminal.write(f"\033[2K\n")

        if use_sync:
            self.terminal.end_synchronized_output()

        self.terminal.write("\033[H")  # Move cursor back to top

    async def _read_input(self) -> None:
        """Read keyboard input in a loop."""
        loop = asyncio.get_event_loop()

        while self._running:
            try:
                # Read a byte from stdin
                data = await loop.run_in_executor(None, sys.stdin.read, 1)
                if not data:
                    continue

                # Handle escape sequences
                if data == "\x1b":
                    # Read the rest of the escape sequence
                    import select
                    more_data = ""
                    try:
                        if hasattr(sys.stdin, "fileno"):
                            ready, _, _ = select.select([sys.stdin], [], [], 0.05)
                            if ready:
                                more_data = await loop.run_in_executor(None, sys.stdin.read, 2)
                    except Exception:
                        pass
                    data = data + more_data

                # Notify listeners
                for listener in self._input_listeners:
                    try:
                        listener(data)
                    except Exception:
                        pass

                # Forward to focused component
                if self._focused:
                    self._focused.handle_key(data)
                    self._render()

            except Exception:
                if not self._running:
                    break

    def start(self) -> None:
        """Start the TUI event loop (synchronous wrapper)."""
        try:
            asyncio.run(self._start_async())
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    async def _start_async(self) -> None:
        """Start the TUI asynchronously."""
        self._running = True

        # Setup terminal
        self.terminal.enter_alternate_screen()
        self.terminal.hide_cursor()
        self.terminal.clear_screen()

        # Initial render
        self._render()

        # Start input reading
        self._input_task = asyncio.create_task(self._read_input())

        # Keep running until stopped
        try:
            while self._running:
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            pass

    def stop(self) -> None:
        """Stop the TUI and restore the terminal."""
        self._running = False

        # Restore terminal
        self.terminal.show_cursor()
        self.terminal.leave_alternate_screen()
        self.terminal.leave_raw_mode()

    def show_overlay(self, component: Component, options: dict[str, Any] | None = None) -> Any:
        """Show an overlay component on top of existing content."""
        # Simplified overlay - just add to root
        self.add_child(component)
        self._render()
        return component

    def hide_overlay(self, handle: Any) -> None:
        """Hide an overlay component."""
        if isinstance(handle, Component):
            self.remove_child(handle)
            self._render()
