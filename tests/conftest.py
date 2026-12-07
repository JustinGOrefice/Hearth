"""Pytest configuration and fixtures."""

import pytest


@pytest.fixture(autouse=True)
def no_python_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep agent tests from starting bash to find out which Python it has."""
    monkeypatch.setattr("hearth.agent.bash_pythons", lambda: None)
