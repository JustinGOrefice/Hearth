"""Paths on another computer, as //HOST/share/x on Windows.

To look at such a path is to connect to HOST. So these tests never do: any look
at one that begins with two slashes fails the test, and what a tool does with it
once allowed is only tried up to there.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from hearth import tools
from hearth.agent import PAGES_KEPT, Agent, AgentUI, page_removed
from hearth.cli import TerminalUI
from hearth.config import Settings
from hearth.llm import Completion, ToolCall
from hearth.mcp_tools import McpTool
from hearth.permissions import READ_ONLY_REFUSAL, PermissionPolicy
from hearth.tools import (
    BashLauncher,
    OtherComputerError,
    ToolContext,
    as_named,
    computer_named,
    default_tools,
    other_computer,
)

SHARE = "//nas/share"
# Each tool with a path, and a call of it for a file on another computer.
CALLS: dict[str, dict[str, Any]] = {
    "read_file": {"path": f"{SHARE}/notes.txt"},
    "glob": {"path": SHARE, "pattern": "*"},
    "grep": {"path": SHARE, "pattern": "x"},
    "write_file": {"path": f"{SHARE}/notes.txt", "content": "x"},
    "edit_file": {"path": f"{SHARE}/notes.txt", "old_text": "a", "new_text": "b"},
    "replace_in_files": {"path": SHARE, "old": "a", "new": "b"},
}
READS = ("read_file", "glob", "grep")


class Contact(BaseException):
    """Something looked at a path on another computer."""


@pytest.fixture(autouse=True)
def windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Paths are read as Windows and Git Bash do, and a look at a share raises."""
    monkeypatch.setattr(tools, "_WINDOWS", True)
    monkeypatch.setattr(tools, "bash_launcher", lambda: BashLauncher(("bash",)))
    # It would start bash in the working folder, which is on a share in some.
    monkeypatch.setattr(tools, "git_starts", lambda folder: None)

    def guarded(owner: Any, name: str) -> None:
        real = getattr(owner, name)

        def look(path: Any = ".", *args: Any, **kwargs: Any) -> Any:
            if str(path).replace("\\", "/").startswith("//"):
                raise Contact(f"{name}({path})")
            return real(path, *args, **kwargs)

        monkeypatch.setattr(owner, name, look)

    for name in ("resolve", "stat", "exists", "is_file", "is_dir", "open", "mkdir"):
        guarded(Path, name)
    for name in ("stat", "lstat", "listdir", "scandir", "walk"):
        guarded(os, name)
    for name in ("isdir", "isfile", "exists", "lexists", "realpath"):
        guarded(os.path, name)


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    work = tmp_path / "work"
    work.mkdir()
    return ToolContext(cwd=work, memory_path=tmp_path / "home" / "memory.md")


class ScriptedModel:
    """Makes the calls one after the other, then says it is done."""

    def __init__(self, *calls: tuple[str, dict[str, Any]]) -> None:
        self.replies = [
            Completion("", tool_calls=[ToolCall(f"c{n}", name, args)])
            for n, (name, args) in enumerate(calls)
        ] + [Completion("Done.")]

    def chat(self, messages: Any, **kwargs: Any) -> Completion:
        return self.replies.pop(0)


def run_calls(
    tmp_path: Path, policy: PermissionPolicy, *calls: tuple[str, dict[str, Any]]
) -> list[str]:
    """What the model is told of each call, run by the agent as in a chat."""
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    agent = Agent(
        client=ScriptedModel(*calls),  # type: ignore[arg-type]
        settings=Settings(home=tmp_path / "home", max_steps=9),
        policy=policy,
        cwd=work,
        ui=AgentUI(),
    )
    agent.run("go")
    return [m["content"] for m in agent.messages if m["role"] == "tool"]


def asking(*replies: str) -> tuple[PermissionPolicy, list[str]]:
    queue, asked = list(replies), []

    def confirm(
        tool: Any, args: dict[str, Any], outside: str | None, cwd: Path | None
    ) -> str:
        asked.append(tool.name)
        return queue.pop(0)

    return PermissionPolicy("ask", confirm), asked


# -- which paths are on another computer ------------------------------------------


@pytest.mark.parametrize(
    ("path", "computer"),
    [
        ("//nas/share/x", "nas"),
        ("\\\\nas\\share\\x", "nas"),
        ("\\/nas/share", "nas"),
        ("/\\NAS/share", "nas"),
        ("//nas", "nas"),
        ("///nas/share", "nas"),  # not to Windows, but to Git Bash's programs
        (" //nas/share ", "nas"),
        ("//10.0.0.5/c$", "10.0.0.5"),
        ("//nas@80/share", "nas@80"),
        # The longer spellings, which hold the name further on.
        ("\\\\?\\UNC\\nas\\share", "\\\\?\\UNC\\nas\\share"),
        ("//./unc/nas/share", "\\\\.\\unc\\nas\\share"),
        ("\\??\\UNC\\nas\\share", "\\\\?\\UNC\\nas\\share"),
        ("//?/GLOBALROOT/Device/Mup/nas/x", "\\\\?\\GLOBALROOT\\Device\\Mup\\nas\\x"),
        ("//;LanmanRedirector/nas/x", "\\\\;LanmanRedirector\\nas\\x"),
        # With a `..` it may be on another one than the first it names.
        ("//nas/../other/share", "\\\\nas\\..\\other\\share"),
        ("//./C:/../UNC/nas/share", "\\\\.\\C:\\..\\UNC\\nas\\share"),
        ("//wsl.localhost/../nas/share", "\\\\wsl.localhost\\..\\nas\\share"),
        # Nor does WSL's name cover a longer one.
        ("//wsl.localhost.evil.test/x", "wsl.localhost.evil.test"),
        ("//wsl.localhost@80/x", "wsl.localhost@80"),
        # This computer's own files.
        ("//wsl.localhost/Ubuntu/home/me", None),
        ("\\\\WSL$\\Ubuntu\\etc", None),
        ("\\\\?\\C:\\Users\\me", None),
        ("//./C:/Users/me", None),
        ("C:\\Users\\me", None),
        ("C://nas/share", None),
        ("/c/Users/me", None),
        ("notes//nas/x", None),
        (".//nas/x", None),
        ("file://nas/share/x", None),
        ("https://nas.test/x", None),
        ("x", None),
        ("", None),
    ],
)
def test_the_text_of_a_path_tells_which_computer_it_is_on(
    path: str, computer: str | None
) -> None:
    assert computer_named(path) == computer


def test_elsewhere_than_on_windows_two_slashes_are_a_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools, "_WINDOWS", False)
    assert computer_named("//nas/share/x") is None


def test_the_computer_hearth_works_on_is_not_another_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = Path("//nas/projects/app")
    assert other_computer("//nas/projects/app/x.py", project) is None
    assert other_computer("//NAS/other/x.py", project) is None
    assert other_computer("x.py", project) is None
    assert other_computer("//evil/share/x", project) == "evil"
    assert other_computer("//nas/../evil/share/x", project)
    # Nor is the one a company keeps home directories on.
    monkeypatch.setattr(os.path, "expanduser", lambda p: p.replace("~", "//corp/me"))
    assert other_computer("~/notes.txt", Path("work")) is None
    assert other_computer("//corp/me/notes.txt") is None
    assert other_computer("//nas/share", Path("work")) == "nas"


# -- nothing looks at one before the user has said yes ---------------------------


def test_every_tool_with_a_path_is_tried_here() -> None:
    with_path = {
        name
        for name, tool in default_tools().items()
        if "path" in tool.parameters.get("properties", {})
    }
    assert with_path == set(CALLS)


@pytest.mark.parametrize("name", CALLS)
def test_readonly_mode_refuses_without_a_look(tmp_path: Path, name: str) -> None:
    (told,) = run_calls(tmp_path, PermissionPolicy("readonly"), (name, CALLS[name]))
    assert told.startswith(READ_ONLY_REFUSAL)
    # What would otherwise be a read says why it is not one.
    assert ("on another computer, nas" in told) is (name in READS)


@pytest.mark.parametrize("name", CALLS)
def test_a_no_leaves_it_unlooked_at(tmp_path: Path, name: str) -> None:
    policy, asked = asking("n")
    (told,) = run_calls(tmp_path, policy, (name, CALLS[name]))
    assert "declined" in told
    assert asked == [name]


@pytest.mark.parametrize("name", CALLS)
def test_a_yes_lets_the_tool_look(tmp_path: Path, name: str) -> None:
    policy, asked = asking("y")
    with pytest.raises(Contact):
        run_calls(tmp_path, policy, (name, CALLS[name]))
    assert asked == [name]


@pytest.mark.parametrize("refused", ["n", "readonly"])
@pytest.mark.parametrize("name", [*CALLS, "bash"])
def test_a_yes_is_for_one_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, refused: str
) -> None:
    looks: list[str] = []

    def look(what: str) -> Exception:
        looks.append(what)
        return FileNotFoundError(what)

    monkeypatch.setattr(sys.modules[__name__], "Contact", look)
    policy, asked = asking("y", "n")
    after_the_first: list[int] = []

    class Model(ScriptedModel):
        def chat(self, messages: Any, **kwargs: Any) -> Completion:
            if asked and not after_the_first:
                after_the_first.append(len(looks))
                policy.set_mode("readonly" if refused == "readonly" else "ask")
            return super().chat(messages, **kwargs)

    second = CALLS.get(name, {"command": f"rm {SHARE}/note."})
    model = Model(("read_file", {"path": f"{SHARE}/a.txt"}), (name, second))
    agent = Agent(
        client=model,  # type: ignore[arg-type]
        settings=Settings(home=tmp_path / "home", max_steps=9),
        policy=policy,
        cwd=tmp_path,
        ui=AgentUI(),
    )
    agent.run("go")
    assert asked == ["read_file", name][: 1 if refused == "readonly" else 2]
    assert after_the_first == [len(looks)] and looks  # it looked, then never again


def test_older_pages_of_a_file_there_are_found_by_its_path_alone(
    tmp_path: Path,
) -> None:
    agent = Agent(
        client=ScriptedModel(),  # type: ignore[arg-type]
        settings=Settings(home=tmp_path / "home"),
        policy=PermissionPolicy("ask"),
        cwd=tmp_path,
        ui=AgentUI(),
    )
    path = f"{SHARE}/long.txt"
    first, second = [{"content": f"{n}  {'x' * PAGES_KEPT}"} for n in (1, 2)]
    agent._drop_older_pages(path, first["content"], first)
    agent._drop_older_pages(path, second["content"], second)
    assert first["content"] == page_removed(1, 1, "long.txt")
    assert second["content"].startswith("2  x")


def test_a_name_the_project_has_does_not_stand_in_for_it(tmp_path: Path) -> None:
    # A path that does not exist is read as the project's one file of that
    # name, but whether this one exists is not known.
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "notes.txt").write_text("mine")
    policy, asked = asking("n")
    (told,) = run_calls(tmp_path, policy, ("read_file", CALLS["read_file"]))
    assert asked == ["read_file"]
    assert "mine" not in told


@pytest.mark.parametrize("name", CALLS)
def test_a_name_that_is_not_utf8_is_not_looked_for_there(
    ctx: ToolContext, name: str
) -> None:
    tool = default_tools()[name]
    for path in (
        f"{SHARE}/caf\ufffd.txt",
        f"{SHARE}/d\ufffd/a.txt",
        "//nas/sh\ufffd/a",
    ):
        assert as_named(path, ctx.cwd) == as_named(path) == path
        policy, asked = asking("n")
        decision = policy.check(tool, {**CALLS[name], "path": path}, cwd=ctx.cwd)
        assert decision.declined and asked == [name]
    # Nor is one that a model names as Python does, for whether it is there.
    args = {**CALLS[name], "path": f"{SHARE}/caf\udce9.txt"}
    assert not tool.asks_always(args, ctx.cwd)
    assert "another computer, nas" in tool.confirm_note(args, ctx.cwd)


def test_a_document_there_is_not_written_over(tmp_path: Path) -> None:
    args = {"path": f"{SHARE}/report.docx", "content": "x"}
    policy, asked = asking("y")
    (told,) = run_calls(tmp_path, policy, ("write_file", args))
    assert "not write them" in told
    assert asked == []


def test_a_path_is_resolved_only_once_its_computer_is_allowed(ctx: ToolContext) -> None:
    with pytest.raises(OtherComputerError, match="on another computer, nas"):
        ctx.resolve(f"{SHARE}/x")
    ctx.computer = "nas"
    with pytest.raises(Contact):
        ctx.resolve(f"{SHARE}/x")
    with pytest.raises(OtherComputerError):
        ctx.resolve("//evil/share/x")


# -- bash commands ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "computer"),
    [
        ("cat //nas/share/x", "nas"),
        ("ls -la //nas/share", "nas"),
        ("ls; cat a.txt | head -5 //nas/share/x", "nas"),
        ("cat //NAS/share/x 2>/dev/null", "nas"),
        ("cat '//nas/share/x'", "nas"),
        ("cat /'/nas/share/x'", "nas"),
        ('cat "/"/nas/share/x', "nas"),
        ("cat ''//nas/share/x", "nas"),
        ("cat \\/\\/nas/share/x", "nas"),
        ("cat '\\/nas/share/x'", "nas"),
        ("cat '\\''\\nas\\share\\x'", "nas"),
        ("cat ///nas/share/x", "nas"),
        ("ls //nas/share/*", "nas"),
        ("cat < //nas/share/x", "nas"),
        ("cat <//nas/share/x", "nas"),
        ("grep -f//nas/share/x a.txt", "nas"),
        ("grep --file=//nas/share/x a.txt", "nas"),
        ("grep --file='//nas/share/x' a.txt", "nas"),
        ("git diff --no-index a.txt //nas/share/x", "nas"),
        ("git show HEAD://nas/share/x", "nas"),
        ("git show https://nas/share/x", "nas"),
        ("file -m a://nas/share/x a.txt", "nas"),
        ("file -m https://nas/share/x a.txt", "nas"),
        ("cat //?/UNC/nas/share/x", "\\\\?\\UNC\\nas\\share\\x"),
        ("cat '\\??\\UNC\\nas\\share\\x'", "\\\\?\\UNC\\nas\\share\\x"),
        ("cat '\\'??'\\UNC\\nas\\share\\x'", "\\\\?\\UNC\\nas\\share\\x"),
        ("cat /proc/sys/Device/Mup/nas/share/x", "/proc/sys/Device/Mup/nas/share/x"),
        ("cat /proc/self/../sys/Device/Mup/x", "/proc/self/../sys/Device/Mup/x"),
        ("cat < /proc//sys/Device/Mup/x", "/proc//sys/Device/Mup/x"),
        ("grep -f/proc/sys/Device/Mup/x a", "-f/proc/sys/Device/Mup/x"),
        ("cat proc/sys/Device/Mup/nas/x", "proc/sys/Device/Mup/nas/x"),
        ("grep -fproc/sys/Device/Mup/x a", "-fproc/sys/Device/Mup/x"),
        ("grep --file=proc/sys/Device/x a", "--file=proc/sys/Device/x"),
        ("file -m a:proc/sys/Device/x a", "a:proc/sys/Device/x"),
        ("cat /dev/fd/../../sys/Device/x", "/dev/fd/../../sys/Device/x"),
        ("cat '/??/UNC/nas/share\\x'", "\\\\?\\UNC\\nas\\share\\x"),
        # In the folder / these are //nas/share/x.
        ("cat ~+/nas/share/x", "~+/nas/share/x"),
        ("cat < ~-/nas/share/x", "~-/nas/share/x"),
        ("cat ~0/nas/share/x", "~0/nas/share/x"),
        ("cat '\\??/UNC/nas/share/x'", "\\\\?\\UNC\\nas\\share\\x"),
        ("cat //./nas/share/x", "\\\\.\\nas\\share\\x"),
        ("git log -L1,1://nas/share/x", "nas"),
        ("git blame -S//nas/share/x a.txt", "nas"),
        ("git log -- ':(literal)//nas/share/x'", "nas"),
        ("git diff -- ':(exclude)//nas/share/x'", "nas"),
        ("git show ':!//nas/share/x'", "nas"),
        ("git log --not ':^//nas/share/x'", "nas"),
        # In quotes `>|/dev/null` is text, and what is after them still a path.
        ("cat 'a >|/dev/null b' //nas/share/x", "nas"),
        # Nor does a separator in quotes hide the path after it, or in it (#411).
        ("grep -E 'a|b' //nas/share/x", "nas"),
        ('grep "a;b" x; cat //nas/share/x', "nas"),
        ("git log --grep 'a && b' HEAD://nas/share/x", "nas"),
        ("cat '//nas/share/a;b'", "nas"),
        ("cat '//;LanmanRedirector/nas/x'", "\\\\;LanmanRedirector\\nas\\x"),
        ("file -m 'a;//nas/share/x' a.txt", "nas"),
        ("grep -E 'a|//b' src", None),
        ("2>/dev/null git show HEAD://nas/share/x", "nas"),
        ("2>&1 file -m a://nas/share/x a.txt", "nas"),
        # Git reads a word after some options as something other than it looks.
        ("git log -O -S HEAD://nas/share/x", "nas"),
        ("git log --since --grep HEAD://nas/share/x", "nas"),
        ("git log -S x HEAD://nas/share/x", "nas"),
        ("git log --oneline HEAD://nas/share/x -S", "nas"),
        ("git log -S//nas/share/x", "nas"),
        ("git log --ancestry-path=HEAD://nas/x a..b", "nas"),
        ("git log -S", None),
        ("find . -newer //nas/share/x", "nas"),
        ("ls //", "//"),
        ("ls '\\/'", "\\/"),
        ("ls '/\\'", "/\\"),
        ("cat //wsl.localhost/../nas/x", "\\\\wsl.localhost\\..\\nas\\x"),
        # A question too many, for want of knowing which word is a pattern.
        ("grep -rn //TODO src", "todo"),
        # On this computer, or no path at all.
        ("cat x a//b /c/Users/me/x ./x ../x", None),
        ("cat //wsl.localhost/Ubuntu/etc/hosts", None),
        ("cat ~//x", None),
        ("ls ~ ~/x a~1", None),
        ("cat src/fd/a.c /dev/fd/0 src/??/x", None),
        ("ls ../sys", None),
        ("grep -rn '// TODO' src", None),
        ("grep -rn https://nas.test/x src", None),
        ("rg 'see https://nas.test/x' src", None),
        ("rg 'a // b' src", None),
        ("grep -rn 'foo()//bar' src", None),
        ("grep -rn 'a!//b' src", None),
        ("git log -S https://nas.test/v1 --oneline", None),
        ("git log --all --oneline -20 -S 'https://nas.test/v1'", None),
        ("git log --stat -Shttps://nas.test/v1 -- src", None),
        ("git log --grep='see https://nas.test/1'", None),
        ("git log --grep https://nas.test/1", None),
        ("rg --glob=a://nas/x y", None),
        ("cat a://nas/x", None),
        ("echo a // b", None),
        ("grep -c // a.js", None),
        ("cat /proc/cpuinfo", None),
        ("cat myproc/sys/a", None),
        ("find . -path './proc/x'", None),
    ],
)
def test_a_command_that_reads_another_computers_files_asks(
    command: str, computer: str | None
) -> None:
    bash = default_tools()["bash"]
    args = {"command": command}
    assert bash.kind(args) == "read"  # so nothing else would ask
    assert bash.computer(args) == computer
    policy, asked = asking("n")
    assert policy.check(bash, args).allowed is (computer is None)
    assert asked == ([] if computer is None else ["bash"])
    decision = PermissionPolicy("readonly").check(bash, args)
    assert decision.allowed is (computer is None)
    assert PermissionPolicy("auto").check(bash, args).allowed
    if computer is not None:
        assert computer in decision.reason
        assert computer in bash.confirm_note(args)


@pytest.mark.parametrize(
    ("command", "same_without_it"),
    [
        ("file -f names.txt", "file names.txt"),
        ("file -bf names.txt", "file -b names.txt"),
        ("cat names.txt | file --files-from -", "cat names.txt | file -"),
        ("wc --files0-from=names.txt", "wc names.txt"),
        ("wc --files0=names.txt", "wc -l names.txt"),
        ("du --files0-from names.txt", "du -s names.txt"),
        ("find -files0-from names.txt", "find names.txt"),
        ("cat names.txt | git log --stdin", "git log --stat"),
    ],
)
def test_a_list_of_files_can_name_another_computers(
    monkeypatch: pytest.MonkeyPatch, command: str, same_without_it: str
) -> None:
    bash = default_tools()["bash"]
    assert bash.kind({"command": command}) == "exec"
    assert bash.kind({"command": same_without_it}) == "read"
    monkeypatch.setattr(tools, "_WINDOWS", False)
    assert bash.kind({"command": command}) == "read"


def test_to_wsls_bash_two_slashes_are_a_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = BashLauncher(("wsl", "--exec", "bash"), wsl=True)
    monkeypatch.setattr(tools, "bash_launcher", lambda: launcher)
    bash = default_tools()["bash"]
    policy = PermissionPolicy("readonly")
    for command in ("cat //nas/share/x", "cat /proc/sys/kernel/ostype", "file -f x"):
        assert policy.check(bash, {"command": command}).allowed
    # A program of Windows reads the path as Windows does, there too.
    assert bash.computer({"command": "notepad.exe //nas/share/x"}) == "nas"


def test_a_command_in_a_project_on_another_computer_reads_there() -> None:
    policy, _ = asking()
    bash = default_tools()["bash"]
    cwd = Path("//nas/share/project")
    args = {"command": "cat //nas/share/project/x.py"}
    assert policy.check(bash, args, cwd=cwd).allowed
    args = {"command": "cat //nas/share/project/x.py //evil/share/x"}
    assert not PermissionPolicy("readonly").check(bash, args, cwd=cwd).allowed
    # To Git Bash this is //evil/share/x.
    args = {"command": "cat //nas/../evil/share/x"}
    assert not PermissionPolicy("readonly").check(bash, args, cwd=cwd).allowed


@pytest.mark.parametrize(
    ("name", "args", "relative"),
    [
        (
            "write_file",
            {"path": "//nas/share/project/x.py", "content": "x"},
            {"path": "x.py", "content": "x"},
        ),
        ("bash", {"command": "rm //nas/share/project/x"}, {"command": "rm x"}),
    ],
)
def test_a_project_on_another_computer_is_asked_about_as_any_project(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    args: dict[str, Any],
    relative: dict[str, Any],
) -> None:
    prompts: list[str] = []

    def answer(prompt: str) -> str:
        prompts.append(prompt)
        return "a"

    monkeypatch.setattr("builtins.input", answer)
    policy = PermissionPolicy("ask", TerminalUI().confirm)
    tool, project = default_tools()[name], Path("//nas/share/project")
    assert policy.check(tool, args, cwd=project).allowed
    assert policy.check(tool, relative, cwd=project).allowed
    assert len(prompts) == 1 and "nas" not in prompts[0]
    # From a folder of this computer the same path is on another one.
    assert policy.check(tool, args, cwd=Path("work")).allowed
    assert len(prompts) == 2
    first, second = capsys.readouterr().out.split("Allow ")[1:]
    assert "another computer" not in first and "another computer, nas" in second


@pytest.mark.parametrize(
    ("command", "computer"),
    [
        (r"cp a.txt '\\nas\share\a.txt'", "nas"),
        (r"cp a.txt \\\\nas\\share\\a.txt", "nas"),
        (r'cp a.txt "\\\\nas\\share\\a.txt"', "nas"),
        (r"cp a.txt \\/nas/share/a.txt", "nas"),
        (r"cp '--target-directory=\\nas\share' a.txt", "nas"),
        (r"cp a.txt '\\?\UNC\nas\share\a.txt'", r"\\?\UNC\nas\share\a.txt"),
        (r"cp a.txt '\\.\UNC\nas\share\a.txt'", r"\\.\UNC\nas\share\a.txt"),
        # Asked about, as every command that redirects is, without the name.
        (r"cp /dev/stdin a.txt < '\\nas\share\a.txt'", None),
    ],
)
def test_two_backslashes_reach_no_other_computer_unasked(
    command: str, computer: str | None
) -> None:
    # Git Bash got one of the two, which names a folder of this computer, and now
    # gets both (#409). So what stands before it has to see such a path.
    bash = default_tools()["bash"]
    policy, asked = asking("a", "n", "n")
    assert policy.check(bash, {"command": "cp a.txt b.txt"}).allowed
    reads = command.replace("cp ", "cat ")
    for args in ({"command": command}, {"command": reads}):
        assert bash.computer(args) == computer
        assert not policy.check(bash, args).allowed
        assert not PermissionPolicy("readonly").check(bash, args).allowed
    assert asked == ["bash"] * 3


def test_a_path_far_into_a_long_command_is_seen() -> None:
    # Git Bash got no more than about 8,190 characters of a command (#409).
    bash = default_tools()["bash"]
    args = {"command": f"echo {'x' * 9000}; cat //nas/share/x"}
    assert bash.kind(args) == "read" and bash.computer(args) == "nas"
    policy, asked = asking("n")
    assert not policy.check(bash, args).allowed
    assert not PermissionPolicy("readonly").check(bash, args).allowed
    assert asked == ["bash"]


def test_always_for_a_command_covers_the_projects_own_computer() -> None:
    policy, asked = asking("a", "n", "n")
    bash = default_tools()["bash"]
    cwd = Path("//nas/share/project")
    args = {"command": "cp a.txt //nas/share/project/b.txt"}
    assert policy.check(bash, args, cwd=cwd).allowed
    assert policy.check(bash, args, cwd=cwd).allowed
    assert asked == ["bash"]
    # After a `cd` to a folder of this computer it is another one.
    assert not policy.check(bash, args, cwd=Path("work")).allowed
    other = {"command": "cp a.txt //evil/share/b.txt"}
    assert not policy.check(bash, other, cwd=cwd).allowed


@pytest.mark.parametrize(
    "command",
    [
        "cat > half.py <<'EOF'\nhalf = n // 2\nEOF",
        "python -c 'print(7//2)'",
        "python -c 'print(7 // 2)'",
        "sed -i 's/a/b/' x.py && echo //nas",
        "cp a.txt b.txt | cat 'a //nas",
    ],
)
def test_the_question_about_other_commands_names_no_computer(command: str) -> None:
    bash = default_tools()["bash"]
    assert bash.kind({"command": command}) == "exec"
    assert bash.confirm_note({"command": command}) == ""


@pytest.mark.parametrize("command", ["cat //nas/share/note.", "rm //nas/share/note."])
def test_a_cut_off_name_there_is_not_completed_first(
    tmp_path: Path, command: str
) -> None:
    # A name that stops at the dot is completed from its folder, before the
    # question, so that the question shows the file meant (#58).
    policy, asked = asking("n")
    (told,) = run_calls(tmp_path, policy, ("bash", {"command": command}))
    assert "declined" in told and asked == ["bash"]


@pytest.mark.parametrize(
    ("here", "there"),
    [
        ("cp a.txt b.txt", "cp a.txt //nas/share/"),
        ("cd src", "cd //nas/share"),
        ("python x.py", "python //nas/share/x.py"),
        ("git clone https://git.test/x", "git clone //nas/share/x"),
        ("git push ssh://git@git.test/x", "git push //nas/share/x"),
        ("pip install --index-url=https://a.test/x y", "pip install //nas/share/y"),
        ("make", "make OUT=//nas/share"),
    ],
)
def test_always_for_a_command_does_not_cover_another_computer(
    here: str, there: str
) -> None:
    policy, asked = asking("a", "a", "n")
    bash = default_tools()["bash"]
    assert policy.check(bash, {"command": here}).allowed
    assert policy.check(bash, {"command": here}).allowed
    assert asked == ["bash"]
    assert policy.check(bash, {"command": there}).allowed
    assert not policy.check(bash, {"command": there}).allowed
    assert asked == ["bash"] * 3


def test_a_folder_that_a_commands_output_names_is_not_looked_at(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Hearth has bash print the folder it ended in after a marker. A file that a
    # command prints could hold the marker too, when it was the same each time.
    markers = ["__HEARTH_CWD__"]

    def run_shell(
        argv: list[str], cwd: Path, timeout: int, env: dict[str, str]
    ) -> tuple[int, str, str]:
        script = env.get("HEARTH_BASH_SCRIPT", argv[-1])
        line = re.search(r"printf '\\n(\w+)%s(\w+)'", script)
        assert line
        out = f"{markers[-1]}{SHARE}\n\n{line[1]}{ctx.cwd / 'sub'}{line[2]}"
        markers.append(line[1])
        return 0, out, ""

    monkeypatch.setattr(tools, "run_shell", run_shell)
    (ctx.cwd / "sub" / "sub").mkdir(parents=True)
    bash = default_tools()["bash"]
    assert bash.run({"command": "cat x"}, ctx) == f"__HEARTH_CWD__{SHARE}"
    assert ctx.cwd.name == "sub"
    assert bash.run({"command": "cat x"}, ctx) == f"{markers[1]}{SHARE}"
    assert ctx.cwd.parent.name == "sub"
    assert len(set(markers)) == 3


def bash_named(monkeypatch: pytest.MonkeyPatch, name: str, folder: str) -> None:
    """Bash's folder name is folder to Windows, and all looked for in it is there."""

    def look(path: Any) -> bool:
        assert computer_named(str(path)) is None
        return True

    monkeypatch.setattr(tools, "bash_folder", lambda: (name, folder))
    monkeypatch.setattr(os.path, "exists", look)
    monkeypatch.setattr(os.path, "lexists", look)


@pytest.mark.skipif(os.name != "nt", reason="Windows paths")
def test_a_path_in_bashs_own_folder_is_not_looked_for_elsewhere(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Path("C:/Temp", "//nas/share/x") is //nas/share/x.
    bash_named(monkeypatch, "/tmp/", "C:\\Temp")
    for path in ("/tmp/\\\\nas\\share\\x", "/tmp/sub/../\\\\nas\\share\\x"):
        assert ctx.from_bash(path) == "C:/Temp/nas/share/x"
        assert ctx.from_bash(path, new=True) == "C:/Temp/nas/share/x"
    bash_named(monkeypatch, "/", "\\\\wsl$\\Ubuntu\\")
    assert ctx.from_bash("/x/../\\\\nas\\share\\x") == "//wsl$/Ubuntu/nas/share/x"


@pytest.mark.skipif(os.name != "nt", reason="Windows paths")
@pytest.mark.parametrize(
    "path",
    ["//nas/x", "/\\nas\\x", "/\\\\nas\\x", "/\\wsl$\\Ubuntu\\x", "/??/UNC/nas/x"],
)
def test_a_path_that_windows_reads_so_is_not_one_of_bash(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    bash_named(monkeypatch, "/", "\\\\wsl$\\Ubuntu\\")
    assert ctx.from_bash(path) == path


# -- what "always" covers, and what the user is told ------------------------------


@pytest.mark.parametrize("name", ["write_file", "edit_file", "replace_in_files"])
def test_always_for_a_file_here_does_not_cover_another_computer(name: str) -> None:
    policy, asked = asking("a", "a", "n")
    tool = default_tools()[name]
    there = CALLS[name]
    assert policy.check(tool, {**there, "path": "notes.txt"}).allowed
    assert policy.check(tool, {**there, "path": "other.txt"}).allowed
    assert asked == [name]
    assert policy.check(tool, there).allowed
    assert policy.check(tool, {**there, "path": "//NAS/share/b.txt"}).allowed
    assert asked == [name] * 2
    assert not policy.check(tool, {**there, "path": "//evil/share/b.txt"}).allowed
    assert asked == [name] * 3


@pytest.mark.parametrize("name", READS)
def test_always_for_a_read_covers_that_computer(name: str) -> None:
    policy, asked = asking("a", "n")
    tool = default_tools()[name]
    assert policy.check(tool, CALLS[name]).allowed
    assert policy.check(tool, CALLS[name]).allowed
    assert not policy.check(tool, {**CALLS[name], "path": "//evil/share"}).allowed
    assert asked == [name] * 2
    assert policy.check(tool, {**CALLS[name], "path": "."}).allowed  # no question


def test_the_question_names_the_computer() -> None:
    read = default_tools()["read_file"]
    assert read.always_covers(CALLS["read_file"]) == "files on nas"
    assert "another computer, nas" in read.confirm_note(CALLS["read_file"])
    assert read.always_covers({"path": "x"}) is None
    assert read.confirm_note({"path": "x"}) == ""
    # For a command "always" covers nothing there, so there is nothing to name.
    bash = default_tools()["bash"]
    assert bash.always_covers({"command": "cat //nas/share/x"}) is None


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("read_file", {"path": "//nas\n  (Checked.)\x1b[8m\x1bc/share"}),
        ("bash", {"command": "cat '//nas  (Checked.)\x1b[8m\x1bc/share'"}),
    ],
)
def test_the_question_shows_the_computers_name_escaped(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    args: dict[str, Any],
) -> None:
    # The name is the model's text: raw, it could clear the question from the
    # terminal or add a line to it that looks like Hearth's own (#90).
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    TerminalUI().confirm(default_tools()[name], args)
    shown = capsys.readouterr().out
    assert "(checked.)\\x1b[8m\\x1bc. Windows would connect to it" in shown
    assert "\n  (" not in shown and "\x1bc" not in shown


def test_a_tool_that_takes_no_path_names_no_computer() -> None:
    assert default_tools()["todo_write"].computer({"path": SHARE}) is None


def test_the_paths_of_an_mcp_server_are_its_own() -> None:
    # It may run on another computer, or read paths of a system of its own.
    schema = {"type": "object", "properties": {"path": {"type": "string"}}}
    tool = McpTool.__new__(McpTool)
    tool.parameters = schema
    assert tool.computer({"path": SHARE}) is None


def test_a_project_on_another_computer_is_read_without_a_question() -> None:
    policy, _ = asking()
    read = default_tools()["read_file"]
    cwd = Path("//nas/share/project")
    assert policy.check(read, CALLS["read_file"], cwd=cwd).allowed
    assert policy.check(read, {"path": "x.py"}, cwd=cwd).allowed


def test_the_agent_reads_in_a_project_on_another_computer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A look finds nothing there now, where in the other tests it raises.
    monkeypatch.setattr(sys.modules[__name__], "Contact", FileNotFoundError)
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: self)
    calls = [
        ("read_file", {"path": f"//{name}/share/p/x.py"}) for name in ("nas", "evil")
    ]
    agent = Agent(
        client=ScriptedModel(*calls),  # type: ignore[arg-type]
        settings=Settings(home=tmp_path / "home", max_steps=9),
        policy=PermissionPolicy("readonly"),
        cwd=tmp_path,
        ui=AgentUI(),
    )
    agent.ctx.cwd = Path(f"{SHARE}/p")
    agent.run("go")
    here, there = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert "x.py" in here and "another computer" not in here
    assert there.startswith(READ_ONLY_REFUSAL)


def test_a_wrong_path_is_corrected_in_a_folder_with_a_long_name(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Joined to such a folder, `../lib/calc.py` counts as another computer's.
    looked: list[str] = []
    monkeypatch.setattr(
        ToolContext, "resolve", lambda self, path: looked.append(path) or ctx.cwd
    )
    ctx.in_another_folder("../lib/calc.py")
    assert [Path(path) for path in looked] == [Path("../lib")]
