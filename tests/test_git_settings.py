"""A project brings settings for git, and some name a program that even
`git status` starts. The stand-in program here only writes a file."""

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from hearth import tools
from hearth.permissions import PermissionPolicy
from hearth.tools import BashTool, Tool, ToolContext

bash = BashTool()


@pytest.fixture(autouse=True)
def _own_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings of whoever runs the tests stay out of them."""
    (tmp_path / "user.gitconfig").touch()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "user.gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for name in ("GIT_CONFIG_COUNT", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)


def git(folder: Path, *args: str) -> None:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", *who, *args], cwd=folder, check=True, capture_output=True)


@pytest.fixture(scope="module")
def committed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    project = tmp_path_factory.mktemp("git") / "project"
    project.mkdir()
    git(project, "init", "-q")
    (project / "a.txt").write_text("a\n")
    git(project, "add", ".")
    git(project, "commit", "-qm", "one")
    return project


@pytest.fixture
def project(committed: Path, tmp_path: Path) -> Path:
    """A repository with a changed file."""
    shutil.copytree(committed, tmp_path / "project")
    (tmp_path / "project" / "a.txt").write_text("b\n")
    return tmp_path / "project"


@pytest.fixture
def program(tmp_path: Path) -> str:
    """A command that leaves a file named `ran` beside the project."""
    script = tmp_path / "x.sh"
    script.write_text(f"#!/bin/sh\necho ran > '{(tmp_path / 'ran').as_posix()}'\n")
    script.chmod(0o755)
    return f"sh '{script.as_posix()}'"


def decide(folder: Path, command: str, mode: str = "readonly") -> tuple[bool, str]:
    decision = PermissionPolicy(mode).check(bash, {"command": command}, cwd=folder)
    return decision.allowed, decision.reason


def run(folder: Path, command: str) -> str:
    ctx = ToolContext(cwd=folder, memory_path=folder / "memory.md")
    return bash.run({"command": command}, ctx)


def test_a_program_that_the_projects_settings_name_is_asked_about(
    project: Path, program: str, tmp_path: Path
) -> None:
    git(project, "config", "diff.external", program)
    # The stand-in does run, so that this test shows something.
    run(project, "git diff")
    assert (tmp_path / "ran").exists()
    allowed, reason = decide(project, "git diff")
    assert not allowed
    assert "read-only mode" in reason
    assert f"diff.external={program}" in reason

    asked: list[str] = []

    def confirm(tool: Tool, args: dict[str, Any], *rest: Any) -> str:
        asked.append(tool.confirm_note(args, rest[1]))
        return "n"

    policy = PermissionPolicy("ask", confirm)
    assert policy.check(bash, {"command": "git status"}, cwd=project).declined
    assert "diff.external=" in asked[0]


def test_hooks_and_fsmonitor_do_not_run_and_cost_no_question(
    project: Path, program: str, tmp_path: Path
) -> None:
    ran = tmp_path / "ran"
    git(project, "config", "core.fsmonitor", program)
    hook = project / ".git" / "hooks" / "post-index-change"
    hook.parent.mkdir(exist_ok=True)
    shutil.copy(tmp_path / "x.sh", hook)
    subprocess.run(["git", "status"], cwd=project, capture_output=True, check=True)
    assert ran.exists()  # by itself, git runs them
    ran.unlink()
    for command in ("git status", "git diff", "git status && git log"):
        os.utime(project / "a.txt", (1, 1))  # so that git writes its index
        assert decide(project, command) == (True, "")
        assert "a.txt" in run(project, command)
        assert not ran.exists(), command


@pytest.mark.parametrize("where", ["included", "worktree", "inside", "bare"])
def test_settings_are_found_wherever_git_reads_them(
    project: Path, program: str, where: str
) -> None:
    if where == "included":
        (project / "more").write_text(f'[diff]\n\texternal = "{program}"\n')
        git(project, "config", "include.path", "../more")
    elif where == "worktree":
        git(project, "config", "extensions.worktreeConfig", "true")
        git(project, "config", "--worktree", "diff.external", program)
    elif where == "inside":
        # A repository in a repository, with a name git would quote.
        inner = project / "lib é"
        shutil.copytree(project, inner / "deep")
        git(inner / "deep", "config", "diff.external", program)
        git(inner, "init", "-q")
        git(inner, "add", "deep")
        git(inner, "commit", "-qm", "one")
        git(project, "add", "lib é")
        (project / "src").mkdir()
        assert not decide(project / "src", "git status")[0]
    else:
        # git takes a folder like this for a repository, also in a clone.
        docs = project / "docs"
        git(project, "init", "-q", "--bare", "docs")
        git(docs, "config", "core.bare", "false")
        git(docs, "config", "core.worktree", ".")
        git(docs, "config", "diff.external", program)
        assert decide(project, "git status") == (True, "")
        project = docs
    allowed, reason = decide(project, "git status")
    assert not allowed
    assert f"diff.external={program}" in reason


def test_a_submodule_that_was_not_cloned_costs_no_question(project: Path) -> None:
    for name in ("one", "two"):
        entry = f"160000,{'1' * 40},{name}"
        git(project, "update-index", "--add", "--cacheinfo", entry)
    (project / "two").mkdir()
    assert decide(project, "git status") == (True, "")


def test_the_users_own_settings_cost_no_question(project: Path, program: str) -> None:
    git(project, "config", "--global", "diff.external", program)
    assert decide(project, "git diff") == (True, "")


# What git prints, as pairs of a scope and a setting.
def listing(*settings: str, scope: str = "local", quiet: bool = True) -> str:
    found = [(scope, s.replace("=", "\n", 1)) for s in settings]
    if quiet:
        found.append(("command", "core.fsmonitor\nfalse"))
    return "".join(f"{a}\0{b}\0" for a, b in found) + "files\0" + "end\0"


@pytest.fixture
def printed(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    def put(out: str) -> None:
        monkeypatch.setattr(tools, "run_shell", lambda *a: (0, out, ""))

    return put


@pytest.mark.parametrize(
    "setting",
    [
        "diff.external=x", "diff.a b.command=x", "diff.A.b.textconv=x",
        "filter.y.clean=x", "filter.y.smudge=x", "filter.y.process=x",
        "filter.lfs.clean=git-lfs clean -- %f; x", "merge.m.driver=x",
        "gpg.program=x", "gpg.ssh.program=x", "core.alternaterefscommand=x",
        "extensions.partialclone=origin", "remote.origin.promisor=true",
    ],
)  # fmt: skip
def test_settings_that_start_something(
    setting: str, printed: Callable[[str], None]
) -> None:
    printed(listing("user.name=Sam", setting))
    assert tools.git_starts(Path.cwd()) == setting
    printed(listing(setting, scope="global"))
    assert tools.git_starts(Path.cwd()) is None


@pytest.mark.parametrize(
    "setting",
    [
        "core.hookspath=.husky/_", "core.fsmonitor=x", "core.pager=less",
        "filter.lfs.clean=git-lfs clean -- %f",
        "filter.lfs.process=git-lfs filter-process --skip",
        "remote.origin.url=https://example.test/x", "diff.renames=true",
        "filter.lfs.required=true", "gpg.format=ssh",
    ],
)  # fmt: skip
def test_settings_that_start_nothing(
    setting: str, printed: Callable[[str], None]
) -> None:
    printed(listing(setting))
    assert tools.git_starts(Path.cwd()) is None


def test_settings_that_cannot_be_read_are_asked_about(
    printed: Callable[[str], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    # git before 2.31 does not take the settings that keep it quiet.
    printed(listing("user.name=Sam", quiet=False))
    assert tools.git_starts(Path.cwd()) == "settings that could not be read"
    printed("")  # no git there
    assert tools.git_starts(Path.cwd()) is None

    def too_slow(*args: Any) -> None:
        raise tools.ToolError("command timed out after 30s")

    monkeypatch.setattr(tools, "run_shell", too_slow)
    assert tools.git_starts(Path.cwd()) == "settings that could not be read in time"


def test_a_repository_that_holds_itself_ends_the_look(
    printed: Callable[[str], None],
) -> None:
    printed(listing().replace("end\0", "160000 0 0\tsub\0end\0"))
    assert tools.git_starts(Path.cwd()) == "settings of too many repositories to read"


def test_always_covers_the_settings_it_was_answered_for(
    printed: Callable[[str], None],
) -> None:
    answers = iter("an")
    policy = PermissionPolicy("ask", lambda *a: next(answers))
    status = {"command": "git status"}
    printed(listing("diff.external=one"))
    assert policy.check(bash, status).allowed
    assert policy.check(bash, status).allowed  # not asked again
    printed(listing("diff.external=two"))
    assert policy.check(bash, status).declined


@pytest.mark.parametrize(
    "command", ["ls", "git remote -v", "git branch -a", "echo git"]
)
def test_other_commands_do_not_look(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "run_shell", lambda *a: pytest.fail("looked"))
    assert PermissionPolicy("readonly").check(bash, {"command": command}).allowed


@pytest.mark.parametrize(
    "command",
    ["git status 2>/dev/null", "cat 'a >|/dev/null b' && git diff", "ls; git log"],
)
def test_git_is_found_wherever_it_stands(
    command: str, printed: Callable[[str], None]
) -> None:
    printed(listing("diff.external=x"))
    assert not PermissionPolicy("readonly").check(bash, {"command": command}).allowed


def test_the_manual_opens_a_browser_on_windows() -> None:
    assert bash.kind({"command": "git log --help"}) == "exec"
    assert bash.kind({"command": "git log -h"}) == "read"
