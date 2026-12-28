"""The question before a call shows what the user is about to approve."""

import io
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from hearth import cli, memory, reminders
from hearth.tools import ToolContext, default_tools

TOOLS = default_tools()


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    project = tmp_path / "project"
    project.mkdir()
    return ToolContext(cwd=project, memory_path=tmp_path / "memory.md")


def question(name: str, args: dict[str, Any], ctx: ToolContext) -> str:
    """What is shown for a call, repaired as the agent repairs it."""
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("builtins.input", lambda prompt: "n")
        args, _ = TOOLS[name].repair(args, ctx)
        ui.confirm(TOOLS[name], args, None, ctx.cwd)
    return str(ui.out.getvalue())  # type: ignore[attr-defined]


def link(link: Path, folder: Path) -> None:
    """A link to a folder: on Windows a junction, which anyone can make."""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(folder), str(link))
    else:
        link.symlink_to(folder)


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("write_file", {"path": "notes/" + "./" * 100 + "last.txt", "content": "x"}),
        ("web_fetch", {"url": "http://a.test/?q=" + "a" * 200 + "&last=1"}),
        ("remember", {"fact": "The user likes tea. " * 10 + "And the last."}),
        ("remind", {"when": "in 1 hour", "text": "tea " * 60 + "last"}),
    ],
)
def test_all_of_a_long_argument_is_shown(
    name: str, args: dict[str, Any], ctx: ToolContext
) -> None:
    out = question(name, args, ctx)
    assert "last" in out and "more characters" not in out


def test_a_files_text_is_cut_and_says_how_much(ctx: ToolContext) -> None:
    out = question("write_file", {"path": "a.txt", "content": "z" * 1500}, ctx)
    assert f'"content": "{"z" * 200}... (1,300 more characters)"' in out


def test_an_edit_shows_what_changes(ctx: ToolContext) -> None:
    (ctx.cwd / "a.py").write_text("x")
    same = "s" * 300
    edit = {"path": "a.py", "old_text": same + "one", "new_text": same + "two"}
    out = question("edit_file", edit, ctx)
    alike = f'"(260 characters that stay as they are) ...{"s" * 40}'
    assert f'"old_text": {alike}one"' in out and f'"new_text": {alike}two"' in out
    short = {**edit, "old_text": "import os", "new_text": "import os, sys"}
    assert '"old_text": "import os"' in question("edit_file", short, ctx)


def test_a_path_through_a_link_shows_where_it_leads(
    ctx: ToolContext, tmp_path: Path
) -> None:
    (tmp_path / "outside").mkdir()
    link(ctx.cwd / "docs", tmp_path / "outside")
    real = os.path.realpath(tmp_path / "outside" / "a.txt")
    out = question("write_file", {"path": "docs/a.txt", "content": "x"}, ctx)
    assert f"this is {cli._visible(real)}\n" in out
    plain = question("write_file", {"path": "src/../a.txt", "content": "x"}, ctx)
    assert "this is" not in plain


def test_replace_in_files_names_the_folder_and_stays_in_it(
    ctx: ToolContext, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    link(ctx.cwd / "shared", outside)
    for folder in (ctx.cwd, outside):
        (folder / "a.py").write_text("fetch_user()\n")
    args = {"old": "fetch_user", "new": "load_user"}
    out = question("replace_in_files", args, ctx)
    assert f"In every file under {cli._visible(str(ctx.cwd))}\n" in out
    result = TOOLS["replace_in_files"].run(args, ctx)
    assert (ctx.cwd / "a.py").read_text() == "load_user()\n"
    assert (outside / "a.py").read_text() == "fetch_user()\n"
    # On Linux the walk does not go into a link at all.
    assert ("Left alone: 1 place in folders that are linked" in result) == (
        os.name == "nt"
    )


def test_what_is_forgotten_or_cancelled_is_shown(ctx: ToolContext) -> None:
    for fact in ("Allergic to penicillin", "Works at Acme as a nurse"):
        memory.add(ctx.memory_path, fact, "2026-12-01")
    out = question("forget", {"fact": "penic"}, ctx)
    assert "This fact: Allergic to penicillin (2026-12-01)\n" in out
    out = question("remember", {"fact": "Works at Acme", "replaces": "nurse"}, ctx)
    assert "This replaces: Works at Acme as a nurse (2026-12-01)\n" in out
    # One that names no fact, or several, takes out none, and none is shown.
    for text in ("a", "Luna", ""):
        assert "This fact" not in question("forget", {"fact": text}, ctx)
    due = datetime.now().astimezone() + timedelta(days=1)
    set_ = reminders.add(ctx.reminders_file, "take the insulin", due, "", due)
    for number in (set_.id, f"#{set_.id}", f" 0{set_.id}"):
        out = question("reminders", {"cancel": number}, ctx)
        assert "This reminder: take the insulin\n" in out
    assert "insulin" not in question("reminders", {"cancel": set_.id + 1}, ctx)


def test_a_fact_named_with_its_date_is_still_the_one_that_goes(
    ctx: ToolContext,
) -> None:
    # Without the date, "Likes tea" is in the second one as well.
    memory.add(ctx.memory_path, "Likes tea", "2026-12-01")
    memory.add(ctx.memory_path, "Likes tea and coffee", "2026-12-05")
    args = {"fact": "Likes tea (2026-12-01)"}
    assert "This fact: Likes tea (2026-12-01)\n" in question("forget", args, ctx)
    args, _ = TOOLS["forget"].repair(args, ctx)
    TOOLS["forget"].run(args, ctx)
    assert memory.read_facts(ctx.memory_path) == ["- Likes tea and coffee (2026-12-05)"]


def test_only_a_fact_that_remember_takes_out_is_shown_as_replaced(
    ctx: ToolContext,
) -> None:
    def replaced(**args: str) -> tuple[bool, list[str]]:
        """Whether the question says that a fact goes, and what does."""
        shown = "This replaces: " in question("remember", args, ctx)
        before = memory.read_facts(ctx.memory_path)
        TOOLS["remember"].run(args, ctx)
        after = memory.read_facts(ctx.memory_path)
        return shown, [memory.text_of(fact) for fact in before if fact not in after]

    for fact in ("Likes tea", "Likes tea and coffee", "Uses Python for data analysis"):
        memory.add(ctx.memory_path, fact, "2026-12-01")
    # "tea" is in two facts, but the new one says the first of them already.
    assert replaced(fact="Likes tea", replaces="tea") == (
        True,
        ["Likes tea and coffee"],
    )
    # About something else, so it stays.
    assert replaced(fact="Has a cat named Milo", replaces="Python") == (False, [])


def test_letters_that_are_drawn_as_nothing_are_shown() -> None:
    assert cli._visible("a\u3164b\u2800\U000e0141") == "a\\u3164b\\u2800\\U000e0141"
    # An emoji's own mark stays, but not one after a letter, or a second one.
    assert cli._visible("fix \u2728\ufe0f") == "fix \u2728\ufe0f"
    assert cli._visible("a\ufe0f") == "a\\ufe0f"
    assert cli._visible("\u2728\ufe0f\ufe0f") == "\u2728\ufe0f\\ufe0f"
    assert cli._visible("\ufe0f") == "\\ufe0f"
    assert json.loads(f'"{cli._visible("c:" + chr(92) + "x" + chr(0x3164))}"') == (
        "c:\\x\u3164"
    )
