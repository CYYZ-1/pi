"""Tests for coding agent tools."""

import os
import tempfile
import pytest
import asyncio

from pi_coding_agent.tools.read import create_read_tool, _read_file
from pi_coding_agent.tools.write import create_write_tool, _write_file
from pi_coding_agent.tools.edit import create_edit_tool, _edit_file
from pi_coding_agent.tools.bash import create_bash_tool, _execute_bash


def _create_temp_file(content: str, suffix: str = ".txt") -> str:
    """Create a temp file that's properly closed (Windows-safe)."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    return path


class TestReadTool:
    @pytest.mark.asyncio
    async def test_read_file(self):
        path = _create_temp_file("Hello, World!\nLine 2\nLine 3")
        try:
            result = await _read_file({"file_path": path})
            assert "Hello, World!" in result
            assert "Line 2" in result
        finally:
            os.unlink(path)

    @pytest.mark.asyncio
    async def test_read_nonexistent_file(self):
        result = await _read_file({"file_path": "/nonexistent/file.txt"})
        assert "Error" in result

    @pytest.mark.asyncio
    async def test_read_directory(self):
        result = await _read_file({"file_path": tempfile.gettempdir()})
        assert "Directory:" in result

    def test_create_tool(self):
        tool = create_read_tool()
        assert tool.name == "read"
        assert tool.execute is not None


class TestWriteTool:
    @pytest.mark.asyncio
    async def test_write_new_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.txt")
            result = await _write_file({"file_path": path, "content": "Hello!"})
            assert "Created" in result
            with open(path) as f:
                assert f.read() == "Hello!"

    @pytest.mark.asyncio
    async def test_write_overwrite_file(self):
        path = _create_temp_file("Old content")
        try:
            result = await _write_file({"file_path": path, "content": "New content"})
            assert "Updated" in result
            with open(path) as fh:
                assert fh.read() == "New content"
        finally:
            os.unlink(path)

    @pytest.mark.asyncio
    async def test_write_creates_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "sub", "dir", "test.txt")
            result = await _write_file({"file_path": path, "content": "Deep file"})
            assert "Created" in result
            assert os.path.exists(path)


class TestEditTool:
    @pytest.mark.asyncio
    async def test_edit_replace(self):
        path = _create_temp_file("Hello World\nGoodbye World")
        try:
            result = await _edit_file({
                "file_path": path,
                "old_string": "Hello World",
                "new_string": "Hi World",
            })
            assert "replaced 1" in result
            with open(path) as fh:
                content = fh.read()
            assert "Hi World" in content
        finally:
            os.unlink(path)

    @pytest.mark.asyncio
    async def test_edit_not_found(self):
        path = _create_temp_file("Hello World")
        try:
            result = await _edit_file({
                "file_path": path,
                "old_string": "Not present",
                "new_string": "Replacement",
            })
            assert "not found" in result
        finally:
            os.unlink(path)

    @pytest.mark.asyncio
    async def test_edit_multiple_occurrences(self):
        path = _create_temp_file("foo bar foo baz foo")
        try:
            result = await _edit_file({
                "file_path": path,
                "old_string": "foo",
                "new_string": "qux",
                "replace_all": True,
            })
            assert "replaced 3" in result
            with open(path) as fh:
                assert fh.read() == "qux bar qux baz qux"
        finally:
            os.unlink(path)


class TestBashTool:
    @pytest.mark.asyncio
    async def test_simple_command(self):
        result = await _execute_bash({"command": "echo hello"})
        assert "hello" in result

    @pytest.mark.asyncio
    async def test_command_with_error(self):
        result = await _execute_bash({"command": "ls /nonexistent_dir_12345"})
        # Should contain error info
        assert result  # Just check it returns something

    @pytest.mark.asyncio
    async def test_empty_command(self):
        result = await _execute_bash({"command": ""})
        assert "Error" in result
