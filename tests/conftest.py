"""Pytest configuration and fixtures."""

from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def no_python_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep agent tests from starting bash to find out which Python it has."""
    monkeypatch.setattr("hearth.agent.bash_pythons", lambda: None)


@pytest.fixture(autouse=True)
def no_sound_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests off the real microphone and speakers, which `hearth
    --doctor` would list. A test that needs sounddevice hands in a stand-in."""
    from hearth import voice

    def refuse() -> Any:
        raise voice.VoiceError("The tests use no sound devices")

    monkeypatch.setattr(voice, "load_sounddevice", refuse)


@pytest.fixture
def ansi_code_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read a file opened without an encoding as Windows does: as cp1252.

    Before Python 3.15, that is the default there, and not UTF-8 (#91). Here
    the default is UTF-8 almost everywhere, so a missing `encoding="utf-8"`
    would pass unnoticed.
    """
    read_text, open_ = Path.read_text, Path.open

    def read(self: Path, encoding: Any = None, *args: Any, **kwargs: Any) -> str:
        return read_text(self, encoding or "cp1252", *args, **kwargs)

    def open_as(
        self: Path, mode: str = "r", buffering: int = -1, encoding: Any = None,
        *args: Any, **kwargs: Any,
    ) -> Any:  # fmt: skip
        if "b" not in mode:
            encoding = encoding or "cp1252"
        return open_(self, mode, buffering, encoding, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(Path, "open", open_as)


@pytest.fixture(autouse=True)
def fixed_schema_tokens(monkeypatch: pytest.MonkeyPatch, request: Any) -> None:
    """Count Hearth's own tool schemas as a fixed 2,048 tokens with the margin,
    and as 1,650 towards a prompt limit.

    They are measured (#159), so every change to a tool's description would
    move the window that many tests check to the token. MCP tools are still
    measured. Mark a test real_schema_tokens to measure Hearth's own too.
    """
    if request.node.get_closest_marker("real_schema_tokens"):
        return
    from hearth import agent
    from hearth.config import CONTEXT_MARGIN
    from hearth.mcp_tools import McpTool

    real = agent.schema_tokens

    def fixed(tools: Any) -> int:
        tools = list(tools)
        mcp = [tool for tool in tools if isinstance(tool, McpTool)]
        own = 2048 - CONTEXT_MARGIN if len(mcp) < len(tools) else 0
        return own + (real(mcp) if mcp else 0)

    monkeypatch.setattr(agent, "schema_tokens", fixed)
    counted = agent.read_schema_tokens

    def fixed_read(tools: Any) -> int:
        mcp = [tool for tool in tools if isinstance(tool, McpTool)]
        return 1650 + (counted(mcp) - agent.TOOL_LIST_TOKENS if mcp else 0)

    monkeypatch.setattr(agent, "read_schema_tokens", fixed_read)
