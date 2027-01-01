"""Files and folders whose name is not valid UTF-8. The model is shown \ufffd for
what UTF-8 has no bytes for, and gives that back as the name (#422)."""

import io
import os
from pathlib import Path
from typing import Any

import pytest

from hearth import tools
from hearth.cli import TerminalUI
from hearth.config import encode_text
from hearth.permissions import NO_WAY_TO_ASK, PermissionPolicy
from hearth.tools import (
    BashTool,
    ToolContext,
    ToolError,
    as_named,
    default_tools,
)
from tests.symlinks import make_symlink
from tests.test_other_computers import run_calls

# On Linux the bytes b"caf\xe9.txt", as in an old archive. NTFS takes the
# character itself.
ODD_FILE, ODD_FOLDER = "caf\udce9.txt", "d\udce9"
SHOWN_FILE, SHOWN_FOLDER = "caf\ufffd.txt", "d\ufffd"


def in_bash(name: str) -> str:
    """A name as the model reads it in bash's output."""
    return os.fsencode(name).decode("utf-8", errors="replace")


def make(path: Path, text: str = "x = 1\n") -> Path:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
    except OSError:
        pytest.skip("this file system takes only names that are UTF-8")
    return path


@pytest.fixture
def work(tmp_path: Path) -> Path:
    folder = tmp_path / "work"
    make(folder / ODD_FILE)
    make(folder / ODD_FOLDER / ODD_FILE)
    return folder


@pytest.fixture
def ctx(work: Path, tmp_path: Path) -> ToolContext:
    return ToolContext(cwd=work, memory_path=tmp_path / "home" / "memory.md")


def call(ctx: ToolContext, name: str, **args: Any) -> str:
    """What the model is told of a call, its path corrected first."""
    tool = default_tools()[name]
    args, note = tool.repair(args, ctx)
    assert note == ""  # it is the file the model was shown
    return encode_text(tool.run(args, ctx)).decode()


def names(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


@pytest.mark.parametrize("name", [SHOWN_FILE, f"{SHOWN_FOLDER}/{SHOWN_FILE}"])
def test_the_name_the_model_was_shown_opens_the_file(
    ctx: ToolContext, work: Path, name: str
) -> None:
    file = work.joinpath(
        *(ODD_FOLDER if part == SHOWN_FOLDER else ODD_FILE for part in name.split("/"))
    )
    assert name in call(ctx, "glob", pattern="*.txt")
    for path in (name, f"./{name}", f"{work.as_posix()}/{name}", f"../work/{name}"):
        assert call(ctx, "read_file", path=path) == "1  x = 1"
    assert call(ctx, "grep", pattern="x", path=name) == f"{name}:1: x = 1"
    edited = call(ctx, "edit_file", path=name, old_text="x = 1", new_text="y = 1")
    assert edited.startswith("Edited") and file.read_text() == "y = 1\n"
    renamed = call(ctx, "replace_in_files", path=name, old="y", new="z")
    assert renamed.startswith("Replaced y") and file.read_text() == "z = 1\n"
    written = call(ctx, "write_file", path=name, content="new\n")
    assert written.startswith("Replaced") and file.read_text() == "new\n"
    # No second file or folder with a \ufffd in its own name.
    assert names(work) == sorted([ODD_FILE, ODD_FOLDER, f"{ODD_FOLDER}/{ODD_FILE}"])


# Four bytes, which glob shows as four \ufffd and bash's output as three.
GBK_FILE = os.fsdecode(b"\xc4\xe3\xba\xc3.txt") if os.name != "nt" else ODD_FILE


def test_the_name_bash_printed_opens_the_file(ctx: ToolContext, work: Path) -> None:
    folder = work / "names"
    make(folder / GBK_FILE)
    printed = in_bash(GBK_FILE)
    assert printed != encode_text(GBK_FILE).decode()
    path = f"names/{printed}"
    assert as_named(path, work) == f"names/{GBK_FILE}"
    assert call(ctx, "read_file", path=path) == "1  x = 1"
    edited = call(ctx, "edit_file", path=path, old_text="x = 1", new_text="y = 1")
    assert edited.startswith("Edited")
    assert (folder / GBK_FILE).read_text() == "y = 1\n"
    assert call(ctx, "glob", pattern=path).endswith("(1 file)")
    assert call(ctx, "grep", pattern="y", include=printed).endswith(":1: y = 1")
    assert names(folder) == [GBK_FILE]


@pytest.mark.skipif(os.name == "nt", reason="read in Windows' own charset there")
def test_the_name_ls_printed_opens_the_file(ctx: ToolContext, work: Path) -> None:
    make(work / "names" / GBK_FILE)
    printed = encode_text(BashTool().run({"command": "ls names"}, ctx)).decode()
    assert call(ctx, "read_file", path=f"names/{printed}") == "1  x = 1"


def test_a_name_bash_printed_is_not_taken_for_another_file(
    ctx: ToolContext, work: Path
) -> None:
    # bash shows the first as glob shows the second. That one was changed then.
    if os.name == "nt":
        meant, other = "a\udce9.txt", "a\udce9\udce8\udce7.txt"
    else:
        meant, other = "a\udce3\udc81.txt", "a\udce9.txt"
    make(work / meant)
    make(work / other)
    printed = in_bash(meant)
    assert printed == encode_text(other).decode()
    with pytest.raises(ToolError) as error:
        call(ctx, "edit_file", path=printed, old_text="x", new_text="y")
    assert "2 names in " in str(error.value)
    assert [(work / name).read_text() for name in (meant, other)] == ["x = 1\n"] * 2


def test_a_folder_named_as_the_home_folder_is_stays_in_the_project(
    ctx: ToolContext, work: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    for variable in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(variable, str(home))
    at_home, inside = home / ODD_FILE, work / "~" / ODD_FILE
    make(at_home)
    make(inside)
    path = f"{work.as_posix()}/~/{SHOWN_FILE}"
    edited = call(ctx, "edit_file", path=path, old_text="x", new_text="inside")
    assert edited.startswith("Edited")
    path = f"./~/{SHOWN_FILE}"
    edited = call(ctx, "edit_file", path=path, old_text="inside", new_text="in it")
    assert edited.startswith("Edited")
    assert (inside.read_text(), at_home.read_text()) == ("in it = 1\n", "x = 1\n")
    # ~ at the start of a path is the home folder, as without such a name.
    write = default_tools()["write_file"]
    args, _ = write.repair({"path": f"~/{SHOWN_FILE}", "content": "new\n"}, ctx)
    assert write.asks_always(args, work)
    assert call(ctx, "read_file", path=f"~/{SHOWN_FILE}") == "1  x = 1"
    wrote = call(ctx, "write_file", path=f"~/{SHOWN_FILE}", content="new\n")
    assert wrote.startswith("Replaced") and at_home.read_text() == "new\n"
    assert names(home) == [ODD_FILE]


@pytest.mark.skipif(os.name != "nt", reason="bash's paths are Windows' own elsewhere")
def test_a_path_bash_printed_can_have_such_a_name_in_it(
    ctx: ToolContext, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hearth.tools.bash_folder", lambda: ("/tmp/", str(work)))
    drive, rest = work.drive[0].lower(), work.as_posix()[2:]
    for start in (f"/{drive}{rest}", f"/mnt/{drive}{rest}", "/tmp"):
        path = f"{start}/{SHOWN_FOLDER}/{SHOWN_FILE}"
        wrote = call(ctx, "write_file", path=path, content=f"{start}\n")
        assert wrote.startswith("Replaced")
        assert call(ctx, "read_file", path=path) == f"1  {start}"
    assert SHOWN_FOLDER not in os.listdir(work)


def test_a_search_takes_the_name_of_a_folder_as_it_was_shown(ctx: ToolContext) -> None:
    found = f"{SHOWN_FOLDER}/{SHOWN_FILE}"
    listed = f"{found}\n(1 file)"
    whole = f"{ctx.cwd.as_posix()}/{SHOWN_FOLDER}/*"
    for args in [
        {"pattern": "*", "path": SHOWN_FOLDER},
        {"pattern": f"{SHOWN_FOLDER}/*"},
        {"pattern": f"{SHOWN_FOLDER}/*", "path": SHOWN_FOLDER},
        {"pattern": whole},
        {"pattern": whole, "path": SHOWN_FOLDER},
    ]:
        assert call(ctx, "glob", **args) == listed, args
    assert call(ctx, "grep", pattern="x", path=SHOWN_FOLDER) == f"{found}:1: x = 1"
    in_folder = call(ctx, "grep", pattern="x", include=f"{SHOWN_FOLDER}/*")
    assert in_folder == f"{found}:1: x = 1"
    assert call(ctx, "glob", pattern="other\ufffd/*") == "No files matched."


def test_a_new_file_goes_in_the_folder_the_model_was_shown(
    ctx: ToolContext, work: Path
) -> None:
    wrote = call(ctx, "write_file", path=f"{SHOWN_FOLDER}/a/new.txt", content="new\n")
    assert wrote.startswith("Created")
    assert (work / ODD_FOLDER / "a" / "new.txt").read_text() == "new\n"
    assert SHOWN_FOLDER not in os.listdir(work)


def test_a_path_is_not_guessed_at(ctx: ToolContext, work: Path) -> None:
    make(work / "caf\u00e9s.txt")
    for path in (
        "other\ufffd.txt",
        "caf\ufffds.txt",  # caf\u00e9s.txt is shown as it is
        f"{SHOWN_FOLDER}x/{SHOWN_FILE}",
        "plain.txt",
    ):
        assert as_named(path, work) == path
        with pytest.raises(ToolError) as error:
            call(ctx, "read_file", path=path)
        assert str(error.value) == f"no such file: {work / path}"
    # What is right in a path is corrected, for the error and for write_file.
    assert as_named(f"{SHOWN_FOLDER}/gone.txt", work) == f"{ODD_FOLDER}/gone.txt"
    # A file with a \ufffd of its own has that name.
    make(work / SHOWN_FILE, "its own\n")
    assert call(ctx, "read_file", path=SHOWN_FILE) == "1  its own"


def test_several_names_that_read_the_same_are_told_of(
    ctx: ToolContext, work: Path
) -> None:
    make(work / "caf\udce8.txt")
    make(work / "d\udce8" / "other.txt")
    for path, unclear in [
        (SHOWN_FILE, SHOWN_FILE),
        (f"{SHOWN_FOLDER}/{SHOWN_FILE}", SHOWN_FOLDER),
    ]:
        assert as_named(path, work) == path
        with pytest.raises(ToolError) as error:
            call(ctx, "read_file", path=path)
        told = f"2 names in {work} look the same to you, as {unclear}, "
        assert told in str(error.value)
    # A new file, as no one file is meant.
    wrote = call(ctx, "write_file", path=SHOWN_FILE, content="new\n")
    assert wrote.startswith("Created")
    for name in (ODD_FILE, "caf\udce8.txt"):
        assert (work / name).read_text() == "x = 1\n"


def test_a_name_is_not_looked_for_in_a_very_large_folder(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for n in range(3):
        make(work / f"{n}.txt")
    monkeypatch.setattr(tools, "_SEARCH_LIMIT", 5)
    assert as_named(SHOWN_FILE, work) == ODD_FILE
    make(work / "one more.txt")
    assert as_named(SHOWN_FILE, work) == SHOWN_FILE


def ask_with(
    monkeypatch: pytest.MonkeyPatch, mode: str, answer: str
) -> tuple[PermissionPolicy, io.StringIO]:
    out = io.StringIO()
    monkeypatch.setattr(
        "builtins.input", lambda prompt="": out.write(prompt) and answer
    )
    return PermissionPolicy(mode, TerminalUI(out=out, color=False).confirm), out


@pytest.mark.parametrize("mode", ["ask", "auto"])
@pytest.mark.parametrize("name", [SHOWN_FILE, f"{SHOWN_FOLDER}/{SHOWN_FILE}"])
def test_the_user_sees_which_file_write_file_replaces(
    work: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, name: str
) -> None:
    file = work / as_named(name, work)
    write = ("write_file", {"path": name, "content": "new\n"})
    policy, out = ask_with(monkeypatch, mode, "n")
    policy.always_allow.add("write_file")
    (told,) = run_calls(tmp_path, policy, write)
    assert "declined" in told and file.read_text() == "x = 1\n"
    asked = out.getvalue()
    assert "caf\\udce9.txt" in asked and "This replaces a file that is there." in asked
    assert "may have meant a new file" in asked
    assert "[a]lways" not in asked
    asked.encode("ascii")  # any terminal can show it
    policy, _ = ask_with(monkeypatch, mode, "y")
    (told,) = run_calls(tmp_path, policy, write)
    assert told.startswith("Replaced") and file.read_text() == "new\n"


def test_auto_mode_asks_only_before_such_a_file_is_replaced(
    work: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy, out = ask_with(monkeypatch, "auto", "n")
    new = {"path": f"{SHOWN_FOLDER}/new.txt", "content": "new\n"}
    edit = {"path": SHOWN_FILE, "old_text": "x", "new_text": "y"}
    told = run_calls(tmp_path, policy, ("write_file", new), ("edit_file", edit))
    assert [text.split()[0] for text in told] == ["Created", "Edited"]
    assert out.getvalue() == ""
    # With nobody to ask, as in VS Code, it is not replaced.
    write = ("write_file", {"path": SHOWN_FILE, "content": "new\n"})
    told = run_calls(tmp_path, PermissionPolicy("auto"), write)
    assert told == [NO_WAY_TO_ASK]
    assert (work / ODD_FILE).read_text() == "y = 1\n"


def test_the_question_has_where_a_link_leads_too(
    work: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = make(work / "sub" / "a.txt")
    make_symlink(work / "l\udce9", work / "sub", target_is_directory=True)
    policy, out = ask_with(monkeypatch, "auto", "n")
    write = ("write_file", {"path": "l\ufffd/a.txt", "content": "new\n"})
    (told,) = run_calls(tmp_path, policy, write)
    assert "declined" in told and real.read_text() == "x = 1\n"
    asked = " ".join(out.getvalue().split())
    assert "This replaces a file that is there." in asked
    assert "Through a link or a short name, this is" in asked


def test_a_folder_is_no_file_that_is_replaced(work: Path) -> None:
    write = default_tools()["write_file"]
    args = {"path": ODD_FOLDER, "content": "new\n"}
    assert not write.asks_always(args, work)
    assert "This replaces" not in write.confirm_note(args, work)


def test_the_working_folder_is_known_beside_one_that_reads_the_same(
    tmp_path: Path,
) -> None:
    work = make(tmp_path / ODD_FOLDER / "a.txt", "mine\n").parent
    make(tmp_path / "d\udce8" / "a.txt", "beside it\n")
    ctx = ToolContext(cwd=work, memory_path=tmp_path / "home" / "memory.md")
    for shown in {SHOWN_FOLDER, in_bash(ODD_FOLDER)}:
        whole = f"{tmp_path.as_posix()}/{shown}"
        assert call(ctx, "read_file", path=f"{whole}/a.txt") == "1  mine"
        assert call(ctx, "glob", pattern="*.txt", path=whole) == "a.txt\n(1 file)"
        wrote = call(ctx, "write_file", path=f"{whole}/new.txt", content="new\n")
        assert wrote.startswith("Created")
        (work / "new.txt").unlink()
        with pytest.raises(ToolError) as error:
            call(ctx, "read_file", path=f"{whole}/gone.txt")
        assert str(error.value) == f"no such file: {work / 'gone.txt'}"
    assert sorted(os.listdir(tmp_path)) == sorted(["d\udce8", ODD_FOLDER])
    # A folder that is there as the path has it is the one that is meant.
    itself = make(tmp_path / SHOWN_FOLDER / "a.txt", "itself\n").parent
    assert call(ctx, "read_file", path=f"{itself.as_posix()}/a.txt") == "1  itself"
    # Nor is it unclear which the working folder is when that is the one.
    with pytest.raises(ToolError) as error:
        call(ToolContext(itself, itself), "read_file", path="gone.txt")
    assert str(error.value) == f"no such file: {itself / 'gone.txt'}"


def test_in_such_a_working_folder_auto_mode_does_not_ask(tmp_path: Path) -> None:
    work = make(tmp_path / ODD_FOLDER / "a.txt").parent
    path = f"{tmp_path.as_posix()}/{SHOWN_FOLDER}/a.txt"
    assert as_named(path, work) == "a.txt"
    write = default_tools()["write_file"]
    args, _ = write.repair({"path": path, "content": "new\n"}, ToolContext(work, work))
    assert PermissionPolicy("auto").check(write, args, cwd=work).allowed
