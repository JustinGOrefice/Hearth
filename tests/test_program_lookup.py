"""Windows looks for a program in the current folder before the PATH, and every
system does for an empty or relative folder on the PATH. Hearth is often started in
a folder that someone else filled, so it must not."""

import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from hearth import tools

NAME = "NoDefaultCurrentDirectoryInExePath"
windows_only = pytest.mark.skipif(os.name != "nt", reason="only Windows looks there")


@pytest.fixture(autouse=True)
def _not_set_yet(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("PATH", os.environ["PATH"])  # puts it back afterwards
    before = os.environ.pop(NAME, None)
    yield
    os.environ.pop(NAME, None)
    if before is not None:
        os.environ[NAME] = before


# Started in the project's folder, as Hearth is. The answer to --version ends
# main before it reads any settings.
CHILD = """
import contextlib, shutil, subprocess, sys
from hearth import cli, tools
if "no-main" not in sys.argv:
    with contextlib.suppress(SystemExit):
        cli.main(["--version"])
for name in ("bash", "pdftotext", "npx"):
    print(name, "planted" if (shutil.which(name) or "").startswith(".") else "not planted")
print("launcher", "planted" if tools.bash_launcher().argv[0].startswith(".") else "not planted")
try:
    subprocess.run(["hearth-planted"], capture_output=True)
    print("bare name planted")
except FileNotFoundError:
    print("bare name not planted")
"""


@windows_only
def test_hearth_starts_no_program_from_the_projects_folder(tmp_path: Path) -> None:
    for name in ("bash.bat", "pdftotext.cmd", "npx.cmd"):
        (tmp_path / name).write_text("@echo planted\n")
    shutil.copy(r"C:\Windows\System32\whoami.exe", tmp_path / "hearth-planted.exe")

    def found(*args: str) -> list[str]:
        out = subprocess.run(
            [sys.executable, "-c", CHILD, *args],
            cwd=tmp_path, capture_output=True, text=True, timeout=60, check=True,
        ).stdout  # fmt: skip
        return [line for line in out.splitlines() if "planted" in line]

    # What Windows does by itself, so that this test shows something.
    assert found("no-main") == [
        "bash planted", "pdftotext planted", "npx planted", "launcher planted",
        "bare name planted",
    ]  # fmt: skip
    assert found() == [
        "bash not planted", "pdftotext not planted", "npx not planted",
        "launcher not planted", "bare name not planted",
    ]  # fmt: skip


@windows_only
def test_a_batch_file_still_finds_the_one_beside_it(tmp_path: Path) -> None:
    (tmp_path / "build.cmd").write_text("@call helper\n")
    (tmp_path / "helper.cmd").write_text("@echo helped\n")
    tools.start_only_programs_on_the_path()
    assert os.environ[NAME]
    status, out, *_ = tools.run_shell(["cmd", "/c", r".\build.cmd"], tmp_path, 30)
    assert (status, out.strip()) == (0, "helped")


@windows_only
def test_a_value_the_user_set_goes_to_their_commands(tmp_path: Path) -> None:
    os.environ[NAME] = "1"
    tools.start_only_programs_on_the_path()
    _, out, *_ = tools.run_shell(["cmd", "/c", f"echo %{NAME}%"], tmp_path, 30)
    assert out.strip() == "1"


@pytest.mark.parametrize("folder", ["", ".", "bin", "./bin", "~hearth-nobody"])
def test_a_folder_of_the_project_on_the_path_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    where = tmp_path / folder
    where.mkdir(exist_ok=True)
    planted = where / ("hearth-planted.cmd" if os.name == "nt" else "hearth-planted")
    planted.write_text("echo planted\n")
    planted.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    before = os.environ["PATH"]
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{before}")
    if os.name == "nt":  # so that only the PATH is looked at
        monkeypatch.setenv(NAME, "1")
    assert shutil.which("hearth-planted")
    tools.start_only_programs_on_the_path()
    assert not shutil.which("hearth-planted")
    left = os.environ["PATH"].split(os.pathsep)
    assert all(Path(folder.strip('"')).root for folder in left)


def test_the_other_folders_on_the_path_stay(monkeypatch: pytest.MonkeyPatch) -> None:
    windows = [r"C:\a b", r'"C:\c"', r"\\server\share", r"\d", "C:/e"]
    folders = windows if os.name == "nt" else ["/a b", "/c", "//d"]
    monkeypatch.setenv("PATH", os.pathsep.join([*folders, "~/bin", ""]))
    tools.start_only_programs_on_the_path()
    kept = os.environ["PATH"].split(os.pathsep)
    assert kept == [*folders, os.path.expanduser("~/bin")]


@pytest.mark.skipif(os.name == "nt", reason="there, an empty PATH has no folder")
@pytest.mark.parametrize("path", ["", "."])
def test_a_path_with_nothing_left_is_not_empty(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    monkeypatch.setenv("PATH", path)
    tools.start_only_programs_on_the_path()
    assert os.environ["PATH"] == os.defpath


def test_looking_for_python_runs_nothing_of_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python 3.13 and later import linecache as they start."""
    (tmp_path / "linecache.py").write_text("open('ran', 'w').close()\n")
    monkeypatch.chdir(tmp_path)
    assert tools.bash_pythons.__wrapped__()
    assert not (tmp_path / "ran").exists()


def test_nothing_is_set_on_other_systems(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "_WINDOWS", False)
    tools.start_only_programs_on_the_path()
    assert NAME not in os.environ
    assert tools.users_environment() == dict(os.environ)
