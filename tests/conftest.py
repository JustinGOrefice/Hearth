"""Pytest configuration and fixtures."""

from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def no_python_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep agent tests from starting bash to find out which Python it has."""
    monkeypatch.setattr("hearth.agent.bash_pythons", lambda: None)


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
