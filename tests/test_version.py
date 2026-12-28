"""The version that `hearth --version` shows is the package's."""

import tomllib
from pathlib import Path

import pytest

from hearth import cli


def test_hearth_version_shows_the_packages_version(
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = Path(__file__).parents[1] / "pyproject.toml"
    version = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"]
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out == f"hearth {version}\n"
