"""A project brings settings for git, and some name a program that even
`git status` starts. The stand-in program here only writes a file."""

import os
import shutil
import subprocess
import sys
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


@pytest.mark.parametrize(
    "command",
    ["git diff -G 'a|b'", "grep 'a;b' a.txt; git diff", "git log --grep 'a;b'"],
)
def test_a_separator_in_quotes_hides_no_git_command(
    project: Path, program: str, command: str
) -> None:
    assert decide(project, command) == (True, "")  # asked about until #411
    git(project, "config", "diff.external", program)
    allowed, reason = decide(project, command)
    assert not allowed
    assert f"diff.external={program}" in reason


def git_alone_runs_it(folder: Path, command: str, ran: Path) -> bool:
    os.utime(folder / "a.txt", (1, 1))  # so that git looks at the file again
    subprocess.run(command.split(), cwd=folder, capture_output=True)
    found = ran.exists()
    ran.unlink(missing_ok=True)
    return found


@pytest.mark.parametrize(
    "attribute, setting, command",
    [
        ("filter=", "filter..clean", "git status"),
        ("diff=", "diff..command", "git diff"),
        ("diff=", "diff..textconv", "git diff"),
        ("text", "hook.x.command", "git status"),
        ("filter=lfs", "lfs.extension.x.clean", "git status"),
    ],
)
def test_a_program_under_a_less_usual_name_is_asked_about(
    project: Path,
    program: str,
    tmp_path: Path,
    attribute: str,
    setting: str,
    command: str,
) -> None:
    git(project, "config", "--global", "filter.lfs.clean", "git-lfs clean -- %f")
    git(project, "config", "--global", "hook.x.event", "post-index-change")
    (project / ".gitattributes").write_text(f"*.txt {attribute}\n")
    if setting.startswith("hook"):
        (project / "a.txt").write_text("a\n")  # not changed after all
    assert decide(project, command) == (True, "")
    git(project, "config", setting, program)
    if not git_alone_runs_it(project, command, tmp_path / "ran"):
        assert setting.startswith(("hook", "lfs"))
        pytest.skip("a git without hooks in its settings, or no Git LFS")
    allowed, reason = decide(project, command)
    assert not allowed
    assert f"{setting}={program}" in reason


@pytest.mark.skipif(not shutil.which("git-lfs"), reason="no Git LFS")
def test_git_lfs_fetches_nothing_and_costs_no_question(
    project: Path, program: str, tmp_path: Path
) -> None:
    """To fetch a file, it can start a program that its settings name."""
    for name, value in {
        "filter.lfs.smudge": "git-lfs smudge -- %f",
        "diff.shown.textconv": "cat",
        "lfs.standalonetransferagent": "x",
        "lfs.customtransfer.x.path": "sh",
        "lfs.customtransfer.x.args": program.partition(" ")[2],
    }.items():
        git(project, "config", "--global", name, value)
    (project / ".gitattributes").write_text("*.txt filter=lfs diff=shown\n")
    (project / "a.txt").write_text(
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{'1' * 64}\nsize 5\n"
    )
    git(project, "add", ".")
    git(project, "commit", "-qm", "two")
    assert git_alone_runs_it(project, "git show", tmp_path / "ran")
    assert decide(project, "git show") == (True, "")
    assert "size 5" in run(project, "git show")
    assert not (tmp_path / "ran").exists()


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


def add_inside(project: Path, name: str, program: str) -> None:
    """A repository inside the project's, with a program in its settings."""
    shutil.copytree(project, project.parent / "inner")
    shutil.move(project.parent / "inner", project / name)
    git(project / name, "config", "diff.external", program)
    git(project, "add", name)


@pytest.mark.parametrize("name", ["lib", "lib é", "lib\udce9"])
def test_a_byte_that_is_no_character_hides_no_repository(
    project: Path, program: str, name: str
) -> None:
    if name == "lib\udce9" and sys.platform != "linux":
        pytest.skip("no file can have this name")
    add_inside(project, name, program)
    with (project / ".git" / "config").open("ab") as config:
        config.write(b"[user]\n\tname = Jos\xe9\n[diff]\n\texternal = caf\xe9\n")
    allowed, reason = decide(project, "git status")
    assert not allowed
    assert f"diff.external={program}" in reason
    assert "diff.external=caf\\xe9" in reason  # which any terminal can print


@pytest.mark.parametrize(
    "name", ["lib\udce9", "a/lib.", "lib /x", "a:b", "a\\b", "lib::$INDEX_ALLOCATION"]
)
def test_a_name_that_windows_does_not_have_is_asked_about(
    name: str, printed: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    printed(listing(), f"160000 0 0\t{name}\0")
    monkeypatch.setattr(tools, "_WINDOWS", True)
    assert tools.git_starts(Path.cwd()) == "settings that could not be read"
    monkeypatch.setattr(tools, "_WINDOWS", False)
    assert tools.git_starts(Path.cwd()) is None
    monkeypatch.setattr(tools, "_WINDOWS", True)
    printed(listing(), "160000 0 0\t../../.a.b/lib c\0")
    assert tools.git_starts(Path.cwd()) is None


def test_git_in_wsl_gets_its_settings_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """wsl.exe hands on only the variables that WSLENV names."""
    launcher = tools.BashLauncher(("wsl.exe", "--exec", "bash"), wsl=True)
    monkeypatch.setattr(tools, "bash_launcher", lambda: launcher)
    monkeypatch.setenv("WSLENV", "MINE/p")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "2")
    calls = []

    def run_shell(
        argv: list[str], cwd: Path, timeout: float, env: dict[str, str], exact: bool
    ) -> tuple[int, str, str]:
        calls.append((argv, env))
        return 0, listing("diff.external=x"), ""

    monkeypatch.setattr(tools, "run_shell", run_shell)
    assert tools.git_starts(Path.cwd()) == "diff.external=x"
    argv, env = calls[0]
    assert argv[:5] == ["wsl.exe", "--exec", "git", "-C", "./"]
    assert env["GIT_CONFIG_COUNT"] == "4"
    assert env["GIT_CONFIG_KEY_2"] == "core.fsmonitor"
    assert set(env["WSLENV"].split(":")) == {*env, "MINE/p"} - {"WSLENV"}


def test_many_repositories_are_all_looked_into(project: Path) -> None:
    names = [f"lib{at}" for at in range(6)]
    for name in names:
        shutil.copytree(project / ".git", project / name / ".git")
        with (project / name / ".git" / "config").open("a") as config:
            config.write(f'[diff "{name}"]\n\tcommand = x\n')
    git(project, "add", *names)
    found = tools.git_starts(project)
    assert found == "; ".join(f"diff.{name}.command=x" for name in names)


def test_a_repository_that_takes_the_folder_around_it_is_asked_about(
    project: Path,
) -> None:
    entry = f"160000,{'1' * 40},lib"
    git(project, "update-index", "--add", "--cacheinfo", entry)
    (project / "lib" / ".git").mkdir(parents=True)  # no repository: git goes up
    assert "settings that could not be read" in decide(project, "git status")[1]


@pytest.mark.parametrize("where", ["in the history", "without its folder"])
def test_git_does_not_go_into_a_submodule_that_was_not_looked_into(
    project: Path, program: str, tmp_path: Path, where: str
) -> None:
    add_inside(project, "lib", program)
    git(project, "commit", "-qm", "two")
    git(project / "lib", "commit", "-qam", "newer")
    git(project, "commit", "-qam", "three")
    if where == "in the history":
        git(project, "rm", "-q", "--cached", "lib")
    else:
        modules = project / ".git" / "modules" / "lib"
        modules.parent.mkdir()
        shutil.move(project / "lib" / ".git", modules)
        shutil.move(project / "lib", project.parent / "moved")
        (project / ".gitmodules").write_text(
            '[submodule "lib"]\n\tpath = lib\n\turl = x\n'
        )
    assert git_alone_runs_it(project, "git log -p --submodule=diff", tmp_path / "ran")
    assert not decide(project, "git log -p --submodule=diff")[0]
    # Their own setting, for all projects, is no choice for this submodule.
    git(project, "config", "--global", "diff.submodule", "diff")
    assert git_alone_runs_it(project, "git log -p", tmp_path / "ran")
    assert decide(project, "git log -p") == (True, "")
    assert "Subproject commit" in run(project, "git log -p")
    assert not (tmp_path / "ran").exists()


@pytest.mark.parametrize(
    "command",
    ["git log -p --submodule", "git diff --submodule=log", "git log --subm=diff",
     "git show --remerge-diff", "git log -m -p --diff-merges=remerge"],
)  # fmt: skip
def test_options_that_go_into_submodules_ask(command: str) -> None:
    assert bash.kind({"command": command}) == "exec"
    assert bash.kind({"command": command.partition(" --")[0]}) == "read"


def test_files_in_another_folder_are_asked_about(project: Path, program: str) -> None:
    """The submodules are there too, and not where Hearth would look."""
    other = project.parent / "other"
    shutil.copytree(project, other / "lib")
    git(other / "lib", "config", "filter.x.clean", program)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=project, capture_output=True, text=True
    ).stdout.strip()
    git(project, "update-index", "--add", "--cacheinfo", f"160000,{head},lib")
    git(project, "config", "core.worktree", "../../other")
    assert "core.worktree=../../other" in decide(project, "git status")[1]


def test_an_ordinary_submodule_costs_no_question(project: Path) -> None:
    """Its settings name its folder, as `git submodule add` writes them."""
    source = project.parent / "source"
    shutil.copytree(project, source)
    allow = ["-c", "protocol.file.allow=always"]
    git(project, *allow, "submodule", "add", "-q", source.as_posix(), "a/lib")
    (project / "a" / "lib" / "src").mkdir()
    for folder in (project, project / "a" / "lib", project / "a" / "lib" / "src"):
        assert decide(folder, "git status") == (True, "")
    git(project / "a" / "lib", "config", "core.worktree", "../../../../a")
    assert "core.worktree=" in decide(project, "git status")[1]


def test_a_submodule_that_was_not_cloned_costs_no_question(project: Path) -> None:
    for name in ("one", "two"):
        entry = f"160000,{'1' * 40},{name}"
        git(project, "update-index", "--add", "--cacheinfo", entry)
    (project / "two").mkdir()
    assert decide(project, "git status") == (True, "")


def test_the_users_own_settings_cost_no_question(project: Path, program: str) -> None:
    git(project, "config", "--global", "diff.external", program)
    assert decide(project, "git diff") == (True, "")


def listing(*settings: str, scope: str = "local", quiet: bool = True) -> str:
    """What git prints for its settings, as pairs of a scope and a setting."""
    found = [(scope, s.replace("=", "\n", 1)) for s in settings]
    if quiet:
        found.append(("command", "core.fsmonitor\nfalse"))
    return "".join(f"{a}\0{b}\0" for a, b in found)


@pytest.fixture
def printed(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    def put(settings: str, files: str = "") -> None:
        def run_shell(argv: list[str], *_: Any, **__: Any) -> tuple[int, str, str]:
            return 0, settings if "config" in argv else files, ""

        monkeypatch.setattr(tools, "run_shell", run_shell)

    return put


@pytest.mark.parametrize(
    "setting",
    [
        "diff.external=x", "diff.a b.command=x", "diff.A.b.textconv=x",
        "filter.y.clean=x", "filter.y.smudge=x", "filter.y.process=x",
        "filter.lfs.clean=git-lfs clean -- %f; x", "merge.m.driver=x",
        "gpg.program=x", "gpg.ssh.program=x", "core.alternaterefscommand=x",
        "diff..command=x", "diff..textconv=x", "filter..process=x", "merge..driver=x",
        "hook.x.command=x", "hook..command=x", "lfs.extension.x.smudge=x",
        "lfs.Extension.x.clean=x", "lfs.customtransfer.x.path=x", "lfs.storage=../x",
        "filter.other.clean=git-lfs clean -- %f", "extensions.partialclone=git-lfs clean",
        "remote.x.partialclonefilter=blob:none", "remote.x.uploadpack=x",
        "core.unsetenvvars=GIT_CONFIG_COUNT", "core.worktree=../x", "diff.submodule=diff",
        "status.submodulesummary=true", "log.diffmerges=remerge", "log.showsignature=true",
        "includeif.onbranch:x.path=y", "core.new=x", "new.setting=x", "hook.x.event=post-index-change",
        "extensions.partialclone=origin", "remote.origin.promisor=true",
    ],
)  # fmt: skip
def test_settings_that_start_something(
    setting: str, printed: Callable[..., None]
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
        "filter.lfs.required=true", "gpg.format=ssh", "core.sshCommand=ssh -i key",
        "branch.a.b.merge=refs/heads/a.b", "branch.main.vscode-merge-base=origin/main",
        "remote.origin.gh-resolved=base", "submodule.lib.active=true", "alias.st=status",
        "lfs.https://example.test/x.git/info/lfs.access=basic", "user.email=s@example.test",
        "include.path=../.gitconfig", "extensions.worktreeconfig=true",
    ],
)  # fmt: skip
def test_settings_that_start_nothing(
    setting: str, printed: Callable[..., None]
) -> None:
    printed(listing(setting))
    assert tools.git_starts(Path.cwd()) is None


def test_settings_that_cannot_be_read_are_asked_about(
    printed: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    # git before 2.31 does not take the settings that keep it quiet.
    printed(listing("user.name=Sam", quiet=False))
    assert tools.git_starts(Path.cwd()) == "settings that could not be read"
    printed("")
    assert tools.git_starts(Path.cwd()) == "settings that could not be read"
    monkeypatch.setattr(tools, "_bash_has_git", lambda folder: False)
    assert tools.git_starts(Path.cwd()) is None

    def too_slow(*args: Any, **kwargs: Any) -> None:
        raise tools.ToolError("command timed out after 30s")

    monkeypatch.setattr(tools, "run_shell", too_slow)
    assert tools.git_starts(Path.cwd()) == "settings that could not be read in time"


def test_a_repository_that_holds_itself_ends_the_look(
    printed: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools.os.path, "lexists", lambda path: True)
    printed(listing("user.name=Sam"), "160000 0 0\tsub\0")
    assert tools.git_starts(Path.cwd()) == "settings of too many repositories to read"


def test_a_repository_inside_without_settings_is_asked_about(
    printed: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Git shows none when it takes the owner for someone else."""
    monkeypatch.setattr(tools.os.path, "lexists", lambda path: True)
    printed(listing("user.name=Sam", scope="global"), "160000 0 0\tsub\0")
    assert tools.git_starts(Path.cwd()) == "settings that could not be read"


def test_always_covers_the_settings_it_was_answered_for(
    printed: Callable[..., None],
) -> None:
    answers = iter("an")
    policy = PermissionPolicy("ask", lambda *a: next(answers))
    status = {"command": "git status"}
    printed(listing("diff.external=one"))
    assert policy.check(bash, status).allowed
    assert policy.check(bash, status).allowed  # not asked again
    printed(listing("diff.external=two"))
    assert policy.check(bash, status).declined


@pytest.mark.parametrize("command", ["ls", "git remote -v", "echo git"])
def test_other_commands_do_not_look(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "git_starts", lambda *args: pytest.fail("looked"))
    assert PermissionPolicy("readonly").check(bash, {"command": command}).allowed


@pytest.mark.parametrize(
    "command",
    [
        "git status 2>/dev/null",
        "cat 'a >|/dev/null b' && git diff",
        "ls; git log",
        "git branch -v",
    ],
)
def test_git_is_found_wherever_it_stands(
    command: str, printed: Callable[..., None]
) -> None:
    printed(listing("diff.external=x"))
    assert not PermissionPolicy("readonly").check(bash, {"command": command}).allowed


@pytest.fixture
def elsewhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A folder here that counts as one on another computer, so that git can run."""

    def named(path: str, cwd: Path | None = None) -> str | None:
        return "nas" if "elsewhere" in path else None

    if tools.bash_launcher().wsl:
        pytest.skip("//HOST/share is a folder of Linux to this git")
    monkeypatch.setattr(tools, "_WINDOWS", True)
    monkeypatch.setattr(tools, "computer_named", named)
    monkeypatch.setattr(tools, "other_computer", named)
    return (tmp_path / "elsewhere" / "x").as_posix()


def leads_to(folder: Path, there: str, how: str) -> None:
    """Make a folder a repository that is, or has its branches, somewhere else."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "f.txt").write_text("f\n")
    if how == "gitdir":
        (folder / ".git").write_text(f"gitdir: {there}\n")
        return
    for name in ("refs", "objects"):
        (folder / ".git" / name).mkdir(parents=True)
    (folder / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (folder / ".git" / "commondir").write_text(f"{there}\n")


@pytest.mark.parametrize("how", ["gitdir", "commondir"])
@pytest.mark.parametrize("inside", ["sub", "a/b/c", "d/new", "a.txt"])
def test_a_folder_in_the_project_can_be_a_repository_elsewhere(
    project: Path, elsewhere: str, inside: str, how: str
) -> None:
    (project / "d").mkdir()
    (project / "d" / "b.txt").write_text("b\n")
    git(project, "add", "d")
    if inside == "a.txt":
        (project / inside).unlink()
    leads_to(project / inside, elsewhere, how)
    for folder in (project, project / "d"):
        for command in ("git status", "git diff", "ls; git status --short"):
            allowed, why = decide(folder, command)
            assert not allowed and "a path on another computer" in why
        assert decide(folder, "git log --oneline")[0]
    if how == "commondir":  # git does look there, so that this test shows something
        assert "elsewhere" in run(project, "git status 2>&1")


@pytest.mark.parametrize(
    ("tracked", "folder"),
    [
        ("Data.txt", "data.txt"),  # ignored under its name on the disk
        ("d", "d"),  # both a file and a folder with files, as in a merge
        ("Dat\udce9.txt", "Dat\u00e9.txt"),
        ("Dat\udc85.txt", "Dat85.txt"),
    ],
)
def test_a_folder_where_a_file_of_the_project_should_be(
    project: Path, elsewhere: str, tracked: str, folder: str
) -> None:
    (project / ".gitignore").write_text("data.txt/\nDat*.txt/\n")
    leads_to(project / folder, elsewhere, "commondir")
    (project / "d").mkdir(exist_ok=True)
    (project / "d" / "b.txt").write_text("b\n")
    files = [f"100644 {'1' * 40} 2\t{tracked}", f"100644 {'1' * 40} 3\td/b.txt", ""]
    until = tools.time.monotonic() + 30
    found = tools._git_elsewhere_inside(project, "\0".join(files), until)
    if os.name == "nt" or tracked == folder:
        assert found == f"a path on another computer, {elsewhere}"


def test_a_folder_named_like_gits_own_is_looked_into(
    project: Path, elsewhere: str
) -> None:
    git(project, "config", "core.ignorecase", "false")
    leads_to(project / "sub" / ".GIT", elsewhere, "gitdir")
    assert not decide(project, "git status")[0]


def test_a_repository_far_down_asks(
    project: Path, elsewhere: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    (project / "sub").mkdir()
    git(project / "sub", "init", "-q")
    assert decide(project, "git status") == (True, "")
    monkeypatch.setattr(tools, "_LONGEST_FOLDER", 10)
    assert "too far down" in decide(project, "git status")[1]
    with pytest.raises(OSError, match="too long"):
        tools._folders_in(str(project / "gone"))


def test_git_does_not_look_into_these_folders(project: Path, elsewhere: str) -> None:
    (project / ".gitignore").write_text("ignored/\n")
    (project / "d").mkdir()
    (project / "d" / "b.txt").write_text("b\n")
    git(project, "add", ".")
    leads_to(project / "ignored" / "deep", elsewhere, "commondir")
    leads_to(project / "d", elsewhere, "commondir")
    assert "elsewhere" not in run(project, "git status 2>&1")
    assert decide(project, "git status") == (True, "")
    assert not decide(project, "git status --ignored")[0]


def test_an_ordinary_repository_in_the_project_costs_no_question(
    project: Path, elsewhere: str
) -> None:
    (project / "tool" / "src").mkdir(parents=True)
    git(project / "tool", "init", "-q")
    git(project, "worktree", "add", "-q", "tree")
    for folder in (project, project / "tool", project / "tree"):
        for command in ("git status", "git diff", "git branch -v", "git remote -v"):
            assert decide(folder, command) == (True, "")


def test_outside_a_repository_no_folder_is_looked_into(
    tmp_path: Path, elsewhere: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    monkeypatch.setattr(tools, "_folders_in", lambda path: pytest.fail("looked"))
    (tmp_path / "plain").mkdir()
    assert decide(tmp_path / "plain", "git status") == (True, "")


def test_too_many_folders_to_look_into_ask(
    project: Path, elsewhere: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = tools.time.monotonic

    def slow(path: str) -> list[str]:
        monkeypatch.setattr(tools.time, "monotonic", lambda: now() + 99)
        return [str(project / "more")]

    monkeypatch.setattr(tools, "_folders_in", slow)
    monkeypatch.setattr(tools, "_git_ignores", lambda *args: [])
    allowed, why = decide(project, "git status")
    assert not allowed and "more folders than could be looked into" in why


@pytest.mark.parametrize(
    ("value", "harmless"),
    [
        ("files", True),
        ("reftable", True),
        ("files:////nas/share/x", False),
        ("reftable://x", False),
    ],
)
def test_where_the_branches_are_kept_can_be_an_address(
    value: str, harmless: bool, printed: Callable[..., None]
) -> None:
    printed(listing(f"extensions.refstorage={value}"))
    assert decide(Path.cwd(), "git log")[0] is harmless


def test_the_manual_opens_a_browser_on_windows() -> None:
    assert bash.kind({"command": "git log --help"}) == "exec"
    assert bash.kind({"command": "git log -h"}) == "read"
