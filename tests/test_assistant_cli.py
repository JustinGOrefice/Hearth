"""Tests for the terminal interface."""

import codecs
import io
import json
import locale
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, TextIO

import httpx
import pytest

from hearth import cli, sessions
from hearth.agent import Agent
from hearth.config import Settings
from hearth.llm import LemonadeClient, ServerError
from hearth.mcp_tools import Form, FormField
from hearth.permissions import NO_WAY_TO_ASK, PermissionPolicy
from hearth.prompt import COMBAT_SECTION
from hearth.tools import BashTool, WebSearchTool, WriteFileTool, search_backend

MODELS = {
    "data": [
        {
            "id": "Qwen3.5-4B-NPU",
            "recipe": "ryzenai-llm",
            "labels": ["chat"],
        },
        {"id": "Phi-4-NPU", "recipe": "ryzenai-llm", "labels": ["chat"]},
    ]
}


def fake_lemonade(
    reply: str = "Hello from the NPU",
    *,
    loaded: dict[str, int] | None = None,
    loads: list[dict[str, Any]] | None = None,
    window: int | None = None,
    load_error: str | None = None,
    asked: list[str] | None = None,
    npu: bool = False,
) -> httpx.MockTransport:
    """A Lemonade that loads models with the window asked for.

    loaded maps the models already loaded to their windows, and loads collects
    the load requests. With window set, every load gets that window whatever
    was asked, as when Lemonade ignores ctx_size. asked collects the last
    message of each chat request. With npu, its models are of the NPU's
    recipe, whose server reads only the end of a long prompt (#380).
    """
    loaded = {} if loaded is None else loaded
    recipe = {"recipe": "ryzenai-llm"} if npu else {}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/health"):
            running = [
                {"model_name": name, "recipe_options": {"ctx_size": size}, **recipe}
                for name, size in loaded.items()
            ]
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "version": "2026.49.0",
                    "all_models_loaded": running,
                },
            )
        if path.endswith("/load"):
            if load_error:
                return httpx.Response(500, json={"error": load_error})
            body = json.loads(request.content)
            if loads is not None:
                loads.append(body)
            loaded.clear()  # one LLM at a time, as Lemonade's default allows
            loaded[body["model_name"]] = window or body["ctx_size"]
            return httpx.Response(200, json={"status": "success"})
        if path.endswith("/models"):
            return httpx.Response(200, json=MODELS)
        if "/models/" in path:
            name = path.rsplit("/", 1)[-1]
            info = {"context_length": loaded.get(name, 32768), **recipe}
            return httpx.Response(200, json=info)
        if path.endswith("/chat/completions"):
            if asked is not None:
                asked.append(json.loads(request.content)["messages"][-1]["content"])
            chunk = {"choices": [{"index": 0, "delta": {"content": reply}}]}
            body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
            return httpx.Response(200, content=body.encode())
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def down() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    return httpx.MockTransport(handler)


@pytest.fixture
def ui() -> cli.TerminalUI:
    return cli.TerminalUI(out=io.StringIO(), color=False)


def output(ui: cli.TerminalUI) -> str:
    assert isinstance(ui.out, io.StringIO)
    return ui.out.getvalue()


# What int() refuses (#526): two characters that str.isdigit() takes, and more
# than the 4,300 digits Python reads.
NOT_NUMBERS = ["²", "①", "9" * 5000]


# What a terminal acts on instead of showing: every control character but a
# newline and a tab.
CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    for name in [
        "HEARTH_BASE_URL",
        "LEMONADE_BASE_URL",
        "HEARTH_MODEL",
        "HEARTH_BACKEND",
    ]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path / "home"))
    return Settings(
        base_url="http://lemonade.test/v1", backend="lemonade", home=tmp_path / "home"
    )


def test_parse_and_build_settings(settings: Settings) -> None:
    args = cli.parse_args(
        ["-p", "hi", "-m", "Phi-4-NPU", "--base-url", "h:1", "--mode", "auto"]
    )
    built = cli.build_settings(args)
    assert args.prompt == "hi"
    assert (built.model, built.base_url, built.permission_mode) == (
        "Phi-4-NPU",
        "http://h:1/v1",
        "auto",
    )


def test_connect_uses_first_url_that_answers(settings: Settings) -> None:
    client = cli.connect(settings, fake_lemonade())
    assert client.base_url == "http://lemonade.test/v1"


def test_connect_skips_a_url_that_is_not_lemonade(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.base_url = None
    monkeypatch.setattr(
        cli,
        "candidate_base_urls",
        lambda port: ["http://other/v1", "http://lemonade/v1"],
    )
    real = fake_lemonade()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "other":
            return httpx.Response(200, text="<html>not lemonade</html>")
        return real.handle_request(request)

    client = cli.connect(settings, httpx.MockTransport(handler))
    assert client.base_url == "http://lemonade/v1"


def test_connect_failure_explains_wsl_fix(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.base_url = None
    monkeypatch.setattr(cli, "candidate_base_urls", lambda port: ["http://a/v1"])
    monkeypatch.setattr(cli, "is_wsl", lambda: True)
    with pytest.raises(ServerError, match="networkingMode=mirrored"):
        cli.connect(settings, down())


def test_doctor(settings: Settings, ui: cli.TerminalUI) -> None:
    loads: list[dict[str, Any]] = []
    assert cli.doctor(settings, ui, fake_lemonade(loads=loads)) == 0
    assert "Lemonade 2026.49.0" in output(ui)
    assert "2 for the NPU" in output(ui)
    # 16,000 of conversation + 2,048 for the reply + 2,048 for the tool list.
    assert loads == [{"model_name": "Qwen3.5-4B-NPU", "ctx_size": 20096}]
    assert "Context window: 20,096 tokens (Hearth needs 20,096)" in output(ui)

    settings.model = "Missing-NPU"
    assert cli.doctor(settings, ui, fake_lemonade()) == 1
    assert "lemonade pull Missing-NPU" in output(ui)
    assert cli.doctor(settings, ui, down()) == 1


def test_doctor_says_how_much_of_a_request_the_npu_server_reads(
    settings: Settings, ui: cli.TerminalUI
) -> None:
    # Lemonade is on another computer here, so the limit is the one measured
    # for the model, not its server's answer (#380).
    assert cli.doctor(settings, ui, fake_lemonade(npu=True)) == 0
    text = " ".join(output(ui).split())
    assert (
        "Prompt limit: Qwen3.5-4B-NPU's server reads only the last 4,096 tokens "
        "of a request, so Hearth keeps about"
    ) in text
    assert "of them for its instructions and the conversation (#380)" in text
    # A model's server that reads no more than Hearth's tools and instructions
    # take gets a warning: the model still answers.
    settings.model = "Phi-4-NPU"
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    assert cli.doctor(settings, ui, fake_lemonade(npu=True)) == 0
    text = " ".join(output(ui).split())
    assert (
        "Note: Phi-4-NPU's server reads only the last 2,048 tokens of each request, "
        "and Hearth's tools and instructions take most or all of them, so "
        "requests can lose their start, where those are (#380)."
    ) in text
    assert "Prompt limit" not in text
    # Other recipes read all that fits in the window.
    settings.model = "Qwen3.5-4B-NPU"
    plain = cli.TerminalUI(out=io.StringIO(), color=False)
    assert cli.doctor(settings, plain, fake_lemonade()) == 0
    assert "Prompt limit" not in output(plain)


def test_doctor_says_how_to_fix_a_small_window(
    settings: Settings, ui: cli.TerminalUI
) -> None:
    # A Lemonade that ignores the ctx_size Hearth asks for, and picks 9,007
    # tokens as it did on the test machine on 2026-12-06.
    assert cli.doctor(settings, ui, fake_lemonade(window=9007)) == 1
    text = " ".join(output(ui).split())
    assert "loaded Qwen3.5-4B-NPU with a context window of 9,007 tokens" in text
    assert "Hearth needs 20,096" in text
    assert "`lemonade config set ctx_size=20096` and `lemonade unload`" in text
    assert "Or set HEARTH_CONTEXT_BUDGET=4911 to fit this window." in text


def test_doctor_reports_a_failed_load(settings: Settings, ui: cli.TerminalUI) -> None:
    lemonade = fake_lemonade(load_error="not enough memory")
    assert cli.doctor(settings, ui, lemonade) == 1
    text = " ".join(output(ui).split())
    assert "could not load Qwen3.5-4B-NPU with a context window of 20,096" in text
    assert "not enough memory" in text
    assert "Lower HEARTH_CONTEXT_BUDGET" in text


def failing(part: str) -> httpx.MockTransport:
    """A Lemonade that answers HTTP 500 to a request with part in its path."""
    real = fake_lemonade()

    def handler(request: httpx.Request) -> httpx.Response:
        if part in request.url.path:
            return httpx.Response(500, json={"error": "out of order"})
        return real.handle_request(request)

    return httpx.MockTransport(handler)


def test_doctor_reports_a_server_that_cannot_list_its_models(
    settings: Settings, ui: cli.TerminalUI
) -> None:
    # It answers its health check, so it was found; then a traceback (#400).
    assert cli.doctor(settings, ui, failing("/models")) == 1
    assert "Could not list the models: " in output(ui)
    assert "out of order" in output(ui)


def test_a_debug_log_that_cannot_be_written_does_not_stop_the_load(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    # Loading writes to it only when Lemonade can't give the model's details,
    # and that ended Hearth with FileNotFoundError (#400).
    settings.debug_log = tmp_path / "missing" / "debug.log"
    settings.base_url = "http://localhost:13305/v1"
    client = cli.connect(settings, failing("/models/"))
    cli.load_or_warn(client, settings, ui)
    assert f"Could not write to {settings.debug_log}" in " ".join(output(ui).split())
    assert cli.doctor(settings, ui, failing("/models/")) == 1


def test_doctor_passes_when_lemonade_does_not_report_the_window(
    settings: Settings, ui: cli.TerminalUI
) -> None:
    real = fake_lemonade()

    def handler(request: httpx.Request) -> httpx.Response:
        if "/models/" in request.url.path:
            return httpx.Response(200, json={"id": settings.model})
        return real.handle_request(request)

    assert cli.doctor(settings, ui, httpx.MockTransport(handler)) == 0
    assert "Lemonade does not report it" in output(ui)


def test_load_model_leaves_a_model_with_enough_room_alone(
    settings: Settings, ui: cli.TerminalUI
) -> None:
    loads: list[dict[str, Any]] = []
    lemonade = fake_lemonade(loaded={settings.model: 31535}, loads=loads)
    client = LemonadeClient(settings.base_url or "", transport=lemonade)
    cli.load_model(client, settings, ui)
    assert loads == []
    assert "Loading" not in output(ui)

    # Loaded with too little room, it is loaded again with enough.
    lemonade = fake_lemonade(loaded={settings.model: 9007}, loads=loads)
    client = LemonadeClient(settings.base_url or "", transport=lemonade)
    cli.load_model(client, settings, ui)
    assert loads == [{"model_name": settings.model, "ctx_size": 20096}]
    assert "Loading Qwen3.5-4B-NPU with a context window of 20,096" in output(ui)


def make_agent(settings: Settings, tmp_path: Path, ui: cli.TerminalUI):
    client = LemonadeClient(settings.base_url or "", transport=fake_lemonade())
    agent = Agent(
        client=client,
        settings=settings,
        policy=PermissionPolicy("ask"),
        cwd=tmp_path,
        ui=ui,
    )
    return agent, client


def test_slash_commands(settings: Settings, tmp_path: Path, ui: cli.TerminalUI) -> None:
    agent, client = make_agent(settings, tmp_path, ui)

    def run(line: str) -> bool:
        return cli.handle_command(line, agent, client, ui)

    assert run("/help") and "/models" in output(ui)
    assert run("/models") and "* Qwen3.5-4B-NPU" in output(ui)
    assert run("/model Phi-4-NPU") and agent.settings.model == "Phi-4-NPU"
    assert "Loading Phi-4-NPU with a context window of 20,096" in output(ui)
    assert agent.context_tokens == 20096
    assert run("/model") and "Current model: Phi-4-NPU" in output(ui)
    assert run("/mode readonly") and agent.policy.mode == "readonly"
    assert run("/mode yolo") and "Unknown permission mode" in output(ui)
    assert run("/todos") and "(no todos)" in output(ui)
    assert run("/memory") and "Nothing remembered yet" in output(ui)
    assert run("/forget 1") and output(ui).count("Nothing remembered yet") == 2
    settings.memory_path.parent.mkdir(parents=True)
    settings.memory_path.write_text("- likes tea\n")
    assert run("/memory") and "likes tea" in output(ui)
    assert run("/reset") and "new conversation" in output(ui)
    assert run("/bogus") and "Unknown command /bogus" in output(ui)
    assert not run("/exit")


def test_combat_turns_on_and_off_for_the_next_request(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)

    def run(line: str) -> str:
        before = len(output(ui))
        assert cli.handle_command(line, agent, client, ui)
        return output(ui)[before:]

    assert COMBAT_SECTION not in agent.system_prompt()
    assert "Combat mode is on" in run("/combat")
    assert COMBAT_SECTION in agent.system_prompt()
    # A word after it is a mistake, and must not switch it: "/combat off"
    # with it off already would turn it on.
    assert "takes nothing after it" in run("/combat off")
    assert COMBAT_SECTION in agent.system_prompt()
    assert "Combat mode is off" in run("/combat")
    assert COMBAT_SECTION not in agent.system_prompt()
    assert "/combat          swearing, jokes and roasts" in run("/help")


def test_the_combat_option_turns_it_on(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HEARTH_COMBAT", raising=False)
    assert cli.build_settings(cli.parse_args([])).combat is False
    assert cli.build_settings(cli.parse_args(["--combat"])).combat is True
    # Without the option, the variable's choice stands.
    monkeypatch.setenv("HEARTH_COMBAT", "on")
    assert cli.build_settings(cli.parse_args([])).combat is True


FACTS = [
    "- Name is Sam (2026-01-02)",
    "- I use npm (2026-03-04)",
    "- Likes tea (2026-03-05)",
]


def test_memory_command_numbers_the_facts_and_forget_removes_one(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    path = settings.memory_path
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(FACTS) + "\n", encoding="utf-8")

    def run(line: str) -> str:
        before = len(output(ui))
        assert cli.handle_command(line, agent, client, ui)
        return output(ui)[before:]

    assert run("/memory") == (
        f"Remembered in {path}:\n"
        "  1. Name is Sam (2026-01-02)\n"
        "  2. I use npm (2026-03-04)\n"
        "  3. Likes tea (2026-03-05)\n"
        "/forget N removes fact N, and /memory edit opens the file in your editor.\n"
    )
    assert run("/forget 2") == "Forgot: I use npm (2026-03-04)\n"
    assert path.read_text(encoding="utf-8").splitlines() == [FACTS[0], FACTS[2]]
    # The numbers are /memory's own, so they move up.
    assert "  2. Likes tea (2026-03-05)\n" in run("/memory")

    for wrong in ["", "3", "0", "tea", "-1", *NOT_NUMBERS]:
        assert run(f"/forget {wrong}") == (
            "Give the number of a fact, 1 to 2, as /memory lists them: /forget 1\n"
        )
    assert path.read_text(encoding="utf-8").splitlines() == [FACTS[0], FACTS[2]]

    # A file saved in another encoding is left as it is.
    data = "- caf\u00e9\n".encode("cp1252")
    path.write_bytes(data)
    assert "is not saved as UTF-8" in run("/forget 1")
    assert path.read_bytes() == data


def long_memory(path: Path) -> list[str]:
    """Forty facts, of which the model sees the newest: a file past the limit."""
    facts = [
        f"- Fact {n} " + "is about something " * 6 + "(2026-01-02)"
        for n in range(1, 41)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(facts) + "\n", encoding="utf-8")
    return facts


def test_memory_command_says_which_facts_the_model_no_longer_sees(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    # Only the newest 3,000 characters reach the prompt, and the oldest
    # facts used to drop out of it without a word (#164).
    agent, client = make_agent(settings, tmp_path, ui)
    facts = long_memory(settings.memory_path)
    shown, left_out = cli.memory.for_prompt(settings.memory_path)
    assert shown.splitlines()[1:] == facts[left_out:] and 0 < left_out < 40

    assert cli.handle_command("/memory", agent, client, ui)
    text = output(ui)
    assert "  1. Fact 1 is about" in text and " 40. Fact 40 is about" in text
    assert text.endswith(
        f"memory.md is past 3,000 characters, so the model no longer sees facts 1 "
        f"to {left_out}, the oldest. Make room with /forget N or /memory edit.\n"
    )

    # With one fact left out, and with none.
    while cli.memory.for_prompt(settings.memory_path)[1] > 1:
        cli.memory.remove(settings.memory_path, [1])
    assert cli.past_limit_note(settings.memory_path) == (
        "memory.md is past 3,000 characters, so the model no longer sees fact 1, "
        "the oldest."
    )
    cli.memory.remove(settings.memory_path, [0])
    assert cli.past_limit_note(settings.memory_path) is None


def test_repl_says_once_when_facts_are_past_the_limit(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    agent, client = make_agent(settings, tmp_path, ui)
    long_memory(settings.memory_path)
    lines = iter(["/help", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert cli.repl(agent, client, ui) == 0
    text = output(ui)
    assert text.count("Note: memory.md is past 3,000 characters") == 1
    assert "the oldest. /memory lists them.\n" in text


def test_memory_edit_opens_the_file_in_the_editor(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    path = settings.memory_path
    ran: list[list[str]] = []

    def editor(command: list[str], **kwargs: Any) -> None:
        ran.append(command)
        # The editor finds the file there, and the user adds two facts.
        assert Path(command[-1]).read_text(encoding="utf-8") == ""
        Path(command[-1]).write_text("- Name is Sam\n\n- Likes tea\n", "utf-8")

    monkeypatch.setattr(cli.subprocess, "run", editor)
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)  # wherever this runs
    monkeypatch.setenv("EDITOR", "code --wait")
    monkeypatch.delenv("VISUAL", raising=False)
    assert cli.handle_command("/memory edit", agent, client, ui)
    assert ran == [["code", "--wait", str(path)]]
    assert output(ui) == "memory.md holds 2 facts.\n"

    # An editor that cannot be started is said, and does not end the session.
    def missing(command: list[str], **kwargs: Any) -> None:
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(cli.subprocess, "run", missing)
    assert cli.handle_command("/memory edit", agent, client, ui)
    assert output(ui).endswith(
        f"Could not open {path} with code: No such file or directory\n"
    )


@pytest.mark.parametrize(
    ("windows", "visual", "editor", "found", "command"),
    [
        (False, "", "vim", ["vim"], ["vim"]),
        (False, "code --wait", "vim", [], ["code", "--wait"]),  # VISUAL first
        (False, "", "'/opt/my editor/ed' -n", [], ["/opt/my editor/ed", "-n"]),
        (False, "", "", ["nano", "vi"], ["nano"]),
        (False, "", "", ["vi"], ["vi"]),
        (False, "", "", [], None),
        (True, "", "", [], ["notepad"]),
        # A path with spaces, as it is and in quotes with an option.
        (True, "", r"C:\Program Files\Notepad++\notepad++.exe",
         [r"C:\Program Files\Notepad++\notepad++.exe"],
         [r"C:\Program Files\Notepad++\notepad++.exe"]),
        (True, "", r'"C:\Program Files\Notepad++\notepad++.exe" -multiInst', [],
         [r"C:\Program Files\Notepad++\notepad++.exe", "-multiInst"]),
    ],
)  # fmt: skip
def test_editor_command(
    monkeypatch: pytest.MonkeyPatch,
    windows: bool,
    visual: str,
    editor: str,
    found: list[str],
    command: list[str] | None,
) -> None:
    monkeypatch.setenv("VISUAL", visual)
    monkeypatch.setenv("EDITOR", editor)
    monkeypatch.setattr(
        cli.shutil, "which", lambda name: name if name in found else None
    )
    assert cli.editor_command(windows) == command


def test_editor_command_gives_the_program_by_its_whole_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Windows starts a program by a bare name only when it is an .exe. VS
    # Code's `code` is code.cmd, which shutil.which finds and Windows does not.
    shim = r"C:\Users\me\AppData\Local\Programs\Microsoft VS Code\bin\code.CMD"
    monkeypatch.delenv("VISUAL", raising=False)
    monkeypatch.setattr(cli.shutil, "which", {"code": shim}.get)
    monkeypatch.setenv("EDITOR", "code")
    assert cli.editor_command(windows=True) == [shim]
    monkeypatch.setenv("EDITOR", "code --wait")
    assert cli.editor_command(windows=True) == [shim, "--wait"]
    monkeypatch.setattr(cli.shutil, "which", {"nano": "/usr/bin/nano"}.get)
    monkeypatch.setenv("EDITOR", "nano -w")
    assert cli.editor_command(windows=False) == ["/usr/bin/nano", "-w"]


@pytest.mark.parametrize("editor", ["hearth-test-editor", "hearth-test-editor --wait"])
def test_memory_edit_starts_an_editor_that_is_a_script(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
    editor: str,
) -> None:
    # No stand-in for subprocess here: the editor is a real script on the
    # PATH that adds a fact to the file it is given last. On Windows it is a
    # .cmd, as VS Code's `code` is.
    agent, client = make_agent(settings, tmp_path, ui)
    folder = tmp_path / "bin"
    folder.mkdir()
    if os.name == "nt":
        (folder / "hearth-test-editor.cmd").write_text(
            "@echo off\n"
            ":next\n"
            'if not "%~2"=="" (shift & goto next)\n'
            'echo - Likes tea>>"%~1"\n'
        )
    else:
        script = folder / "hearth-test-editor"
        script.write_text(
            '#!/bin/sh\nfor last; do :; done\necho "- Likes tea" >> "$last"\n'
        )
        script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("EDITOR", editor)
    monkeypatch.delenv("VISUAL", raising=False)
    if os.name == "nt":
        # What Windows does with the bare name, which is why it is not used.
        with pytest.raises(FileNotFoundError):
            cli.subprocess.run(["hearth-test-editor", str(tmp_path / "x")], check=False)

    assert cli.handle_command("/memory edit", agent, client, ui)

    assert output(ui) == "memory.md holds 1 fact.\n"
    assert cli.memory.read_facts(settings.memory_path) == ["- Likes tea"]


@pytest.mark.usefixtures("ansi_code_page")
def test_memory_command_reads_the_file_as_utf8(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    # remember writes UTF-8. Read with Windows' default encoding, the second
    # byte of the \u00c1 has no character, and the error ended the session (#91).
    agent, client = make_agent(settings, tmp_path, ui)
    settings.memory_path.parent.mkdir(parents=True)
    settings.memory_path.write_text("- Name is \u00c1lvaro\n", encoding="utf-8")
    assert cli.handle_command("/memory", agent, client, ui)
    assert "Name is \u00c1lvaro" in output(ui)
    # Bytes that are not UTF-8, from a file saved by hand in another
    # encoding, are shown as \ufffd and do not end the session either.
    settings.memory_path.write_bytes("- caf\u00e9\n".encode("cp1252"))
    assert cli.handle_command("/memory", agent, client, ui)
    assert "1. caf\ufffd" in output(ui)


def test_models_command_reports_errors(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    agent, _ = make_agent(settings, tmp_path, ui)
    broken = LemonadeClient("http://x/v1", transport=down())
    assert cli.handle_command("/models", agent, broken, ui)
    assert "Cannot reach Lemonade" in output(ui)


def test_main_one_shot(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    loads: list[dict[str, Any]] = []
    lemonade = fake_lemonade(loads=loads)
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=lemonade),
    )
    assert cli.main(["-p", "hi", "--cwd", str(tmp_path)]) == 0
    assert "Hello from the NPU" in capsys.readouterr().out
    assert loads == [{"model_name": "Qwen3.5-4B-NPU", "ctx_size": 20096}]


@pytest.mark.parametrize("args", [[], ["-p", "hi"]], ids=["chat", "one prompt"])
def test_main_says_once_that_memory_is_not_utf8(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path,
    args: list[str],
) -> None:  # fmt: skip
    # The letter reached the model garbled, and only a change to the file said
    # why (#417).
    settings.home.mkdir(parents=True)
    settings.memory_path.write_bytes("- Lives in Köln\n".encode("cp1252"))
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=fake_lemonade()),
    )
    lines = iter(["hi", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert cli.main([*args, "--cwd", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "Hello from the NPU" in text
    assert text.count(f"{settings.memory_path} is not saved as UTF-8") == 1


def test_main_carries_on_when_the_load_fails(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    lemonade = fake_lemonade(load_error="not enough memory")
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=lemonade),
    )
    assert cli.main(["-p", "hi", "--cwd", str(tmp_path)]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "Could not load Qwen3.5-4B-NPU" in text and "not enough memory" in text
    assert "Lemonade will choose the window" in text
    assert "Hello from the NPU" in text


def test_main_reports_connection_failure(
    monkeypatch: pytest.MonkeyPatch, capsys, settings: Settings
) -> None:
    def fail(_: Any) -> LemonadeClient:
        raise ServerError("Could not reach Lemonade Server.")

    monkeypatch.setattr(cli, "connect", fail)
    assert cli.main(["-p", "hi"]) == 1
    assert "Could not reach" in capsys.readouterr().out


def test_main_stops_on_a_working_folder_that_is_not_there(
    monkeypatch: pytest.MonkeyPatch, capsys, settings: Settings, tmp_path: Path
) -> None:
    # A typo in --cwd stops before connecting, rather than starting a session
    # in which every command fails (#92).
    connects: list[Settings] = []
    monkeypatch.setattr(cli, "connect", connects.append)
    gone = tmp_path / "mispelled"
    assert cli.main(["-p", "run the tests", "--cwd", str(gone)]) == 1
    assert f"{gone} is not a folder." in capsys.readouterr().out
    # A file is not a folder either.
    file = tmp_path / "notes.txt"
    file.write_text("x")
    assert cli.main(["--cwd", str(file)]) == 1
    assert f"{file} is not a folder." in capsys.readouterr().out
    assert connects == []


def test_main_doctor_and_bad_env(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    monkeypatch.setattr(cli, "doctor", lambda s, ui: 0)
    assert cli.main(["--doctor"]) == 0
    monkeypatch.setenv("HEARTH_PERMISSION_MODE", "yolo")
    assert cli.main(["--doctor"]) == 2


def test_repl_session(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    agent, client = make_agent(settings, tmp_path, ui)
    lines = iter(["", "/help", "hello", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert cli.repl(agent, client, ui) == 0
    text = output(ui)
    assert "Hearth" in text and "Hello from the NPU" in text
    assert "context window" not in text


def test_repl_says_when_the_model_was_loaded_with_a_small_window(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Lemonade picks the window when it loads the model: 31,535 tokens one
    # day and 9,007 the next on the same machine.
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    agent, client = make_agent(settings, tmp_path, ui)
    agent.context_tokens = 9007
    assert agent.budget == 9007 - settings.max_tokens - 2048
    monkeypatch.setattr("builtins.input", lambda prompt="": "/exit")
    assert cli.repl(agent, client, ui) == 0
    text = " ".join(output(ui).split())
    assert "with a context window of 9,007 tokens" in text
    assert f"leaves about {agent.budget:,} for the conversation" in text
    assert "`hearth --doctor` says how to fix it" in text
    agent.context_tokens = 32768
    assert cli.small_window_note(agent) is None


def test_repl_says_when_the_prompt_limit_leaves_no_room_for_hearth(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Phi-4-NPU's server reads 2,048 tokens of a prompt: less than Hearth's
    # tools and instructions (#380).
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    settings.model = "Phi-4-NPU"
    client = LemonadeClient(settings.base_url or "", transport=fake_lemonade(npu=True))
    agent = Agent(
        client=client,
        settings=settings,
        policy=PermissionPolicy("ask"),
        cwd=tmp_path,
        ui=ui,
    )
    monkeypatch.setattr("builtins.input", lambda prompt="": "/exit")
    assert cli.repl(agent, client, ui) == 0
    text = " ".join(output(ui).split())
    assert "Phi-4-NPU's server reads only the last 2,048 tokens of each request" in text
    assert "so requests can lose their start, where those are (#380)" in text
    # The window is not what is short: that note stays out.
    assert "context window" not in text
    # A limit that leaves room is kept to without a word.
    shown = len(output(ui))
    assert cli.handle_command("/model Qwen3.5-4B-NPU", agent, client, ui)
    assert agent.prompt_limit == 4096 and agent.limit_budget
    assert "reads only the last" not in output(ui)[shown:]
    assert cli.small_window_note(agent) is None
    # Switching back says it again.
    assert cli.handle_command("/model Phi-4-NPU", agent, client, ui)
    assert "reads only the last 2,048 tokens" in " ".join(output(ui)[shown:].split())


def test_one_prompt_says_when_the_projects_instructions_are_cut(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    # A script's run has no chat that shows the note at its start (#448).
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient(
            "http://lemonade.test/v1", transport=fake_lemonade(npu=True)
        ),
    )

    def said() -> str:
        assert cli.main(["-p", "hi", "--cwd", str(tmp_path)]) == 0
        return " ".join(capsys.readouterr().out.split())

    rules = tmp_path / "HEARTH.md"
    rules.write_text("- Ask before you change it.\n" * 20, encoding="utf-8")
    assert "HEARTH.md" not in said()
    rules.write_text("- Ask before you change it.\n" * 300, encoding="utf-8")
    text = said()
    assert "(Of HEARTH.md, the model gets only the first " in text
    assert "Hello from the NPU" in text


def ctrl_c_as_it_loads() -> LemonadeClient:
    lemonade = fake_lemonade()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/load"):
            raise KeyboardInterrupt
        return lemonade.handle_request(request)

    transport = httpx.MockTransport(handler)
    return LemonadeClient("http://lemonade.test/v1", transport=transport)


def without_the_model() -> LemonadeClient:
    lemonade = fake_lemonade(load_error="model not found")
    return LemonadeClient("http://lemonade.test/v1", transport=lemonade)


def uninterrupted[T](call: Callable[[], T]) -> T:
    """What call gives. A Ctrl-C it lets out fails the test, not the whole run."""
    try:
        return call()
    except KeyboardInterrupt:
        raise AssertionError("Ctrl-C came out as a traceback") from None


def test_model_keeps_the_old_one_when_the_name_is_not_there(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    agent, _ = make_agent(settings, tmp_path, ui)
    old, window = settings.model, agent.context_tokens
    client = without_the_model()
    assert cli.handle_command("/model qwen3.5-4b", agent, client, ui)
    assert agent.settings.model == old and agent.context_tokens == window
    text = output(ui)
    assert "Could not load qwen3.5-4b: " in text and "model not found" in text
    assert "It is not downloaded. Did you mean Qwen3.5-4B-NPU?" in text
    assert "`lemonade pull NAME`" in text and f"Still on {old}." in text
    assert "Switched" not in text and "will choose the window" not in text
    # Nothing like it is there.
    assert cli.handle_command("/model zzz", agent, client, ui)
    assert "Did you mean" not in output(ui)[len(text) :]


def test_model_switches_to_a_model_that_is_there_though_its_load_failed(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    # It may still answer, in the window the server chooses (#45).
    agent, _ = make_agent(settings, tmp_path, ui)
    client = without_the_model()
    assert cli.handle_command("/model Phi-4-NPU", agent, client, ui)
    assert agent.settings.model == "Phi-4-NPU"
    assert "Switched to Phi-4-NPU." in output(ui)
    assert "will choose the window" in " ".join(output(ui).split())


def test_a_switch_that_fails_half_way_keeps_the_old_model(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    old = settings.model

    def breaks(*args: Any) -> int:
        raise RuntimeError("bug")

    monkeypatch.setattr(cli, "load_or_warn", breaks)
    with pytest.raises(RuntimeError):
        cli.handle_command("/model Phi-4-NPU", agent, client, ui)
    assert agent.settings.model == old


def test_ctrl_c_while_a_switch_loads_keeps_the_old_model(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    agent, _ = make_agent(settings, tmp_path, ui)
    old, window = settings.model, agent.context_tokens
    client = ctrl_c_as_it_loads()
    assert uninterrupted(
        lambda: cli.handle_command("/model Phi-4-NPU", agent, client, ui)
    )
    assert agent.settings.model == old and agent.context_tokens == window
    text = " ".join(output(ui).split())
    assert (
        f"Stopped. Still on {old}. If the server has dropped it, "
        f"/model {old} loads it again."
    ) in text
    assert "Switched" not in output(ui)


@pytest.mark.parametrize(("args", "code"), [([], 0), (["-p", "hi"], 1)])
def test_ctrl_c_while_the_model_loads_at_start_up(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    code: int,
) -> None:
    monkeypatch.setattr(cli, "connect", lambda settings: ctrl_c_as_it_loads())
    monkeypatch.setattr("builtins.input", lambda prompt="": "/exit")
    # The chat goes on to its prompt, where /model can switch; -p stops.
    assert uninterrupted(lambda: cli.main([*args, "--cwd", str(tmp_path)])) == code
    text = capsys.readouterr().out
    assert "Stopped." in text and "Hello from the NPU" not in text
    again = f"/model {settings.model} loads it again. /model NAME switches."
    assert (again in " ".join(text.split())) == (not args)


def test_start_up_says_when_the_model_is_not_there(
    settings: Settings, ui: cli.TerminalUI
) -> None:
    settings.model = "qwen3.5-4b"
    client = without_the_model()
    assert cli.load_or_warn(client, settings, ui) is None
    assert "It is not downloaded. Did you mean Qwen3.5-4B-NPU?" in output(ui)
    assert "will choose the window" not in output(ui)


def test_repl_exits_on_eof(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    agent, client = make_agent(settings, tmp_path, ui)

    def eof(prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert cli.repl(agent, client, ui) == 0


# The prompt and the line editor (#231)

BOLD_PROMPT = "\x01\x1b[1m\x02›\x01\x1b[0m\x02 "
DIM_MORE = "\x01\x1b[2m\x02…\x01\x1b[0m\x02 "


def test_for_line_editor_marks_each_colour_code() -> None:
    assert cli.for_line_editor("\x1b[1m›\x1b[0m ") == BOLD_PROMPT
    assert cli.for_line_editor("\x1b[1;31mred\x1b[0m!") == (
        "\x01\x1b[1;31m\x02red\x01\x1b[0m\x02!"
    )
    assert cli.for_line_editor("› ") == "› "


@pytest.mark.parametrize(
    ("color", "marks", "prompts"),
    [
        (True, True, (BOLD_PROMPT, DIM_MORE)),
        # Without a line editor that takes them, the marks would be printed.
        (True, False, ("\x1b[1m›\x1b[0m ", "\x1b[2m…\x1b[0m ")),
        (False, True, ("› ", "… ")),
    ],
)
def test_repl_prompts(color: bool, marks: bool, prompts: tuple[str, str]) -> None:
    got = cli.repl_prompts(cli.Style(color), marks)
    assert got == prompts
    for prompt in got:
        # libedit counts a newline in a prompt as a column, and leaves out a
        # marked code at its end: there, the reset that ends the bold.
        assert "\n" not in prompt and prompt.endswith(" ")


def test_repl_writes_the_blank_line_before_the_prompt(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = cli.TerminalUI(out=io.StringIO(), color=True)
    agent, client = make_agent(settings, tmp_path, ui)
    seen: list[tuple[str, str]] = []

    def eof(prompt: str = "") -> str:
        seen.append((prompt, output(ui)))
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    monkeypatch.setattr(cli, "_setup_readline", lambda history: True)
    assert cli.repl(agent, client, ui) == 0
    [(prompt, before)] = seen
    assert prompt == BOLD_PROMPT
    assert before.endswith("/help for commands\x1b[0m\n\n")


PROMPT_SCRIPT = """
import sys
from pathlib import Path

from hearth import cli

marks = cli._setup_readline(Path(sys.argv[1]))
ui = cli.TerminalUI(color=True)
prompt, more = cli.repl_prompts(ui.style, marks)
ui.blank_line()
print("GOT", repr(cli.read_message(prompt, more)[0]), flush=True)
"""


def read_until(fd: int, end: bytes, seconds: float = 10.0) -> bytes:
    """What the pseudo-terminal gives until `end` has come, or time is up."""
    import select

    got = b""
    stop = time.monotonic() + seconds
    while end not in got and time.monotonic() < stop:
        if select.select([fd], [], [], 0.1)[0]:
            try:
                chunk = os.read(fd, 4096)
            except OSError:  # the other side has closed
                break
            if not chunk:
                break
            got += chunk
    return got


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pseudo-terminal")
def test_backspace_at_the_prompt_redraws_where_the_text_is(tmp_path: Path) -> None:
    # Typed at Hearth's prompt in WSL, "sfkhebw", two backspaces and "WDQWd"
    # showed as "› sfkhebw         WDQWd": libedit counted the prompt's colour
    # codes as columns, so each backspace moved the cursor to column 18 or
    # 17 and cleared from there (#231).
    readline = pytest.importorskip("readline")
    if getattr(readline, "backend", "") != "editline":
        pytest.skip("libedit only: GNU readline steps back a column at a time")
    import pty

    script = tmp_path / "prompt.py"
    script.write_text(PROMPT_SCRIPT, encoding="utf-8")
    main, side = pty.openpty()
    child = subprocess.Popen(
        [sys.executable, str(script), str(tmp_path / "history")],
        stdin=side,
        stdout=side,
        stderr=side,
        start_new_session=True,
        # Where TERM is unset or dumb, as in CI, libedit draws the whole line
        # again at each key and never moves to a column, so the count of the
        # prompt does not show. Terminals people type in move to columns.
        env={**os.environ, "TERM": "xterm-256color"},
    )
    os.close(side)
    try:
        # Typed before the prompt is drawn, the keys could reach the terminal
        # before libedit takes it over, and the terminal would do the editing.
        shown = read_until(main, "\x1b[1m›\x1b[0m ".encode())
        assert shown.endswith("\x1b[1m›\x1b[0m ".encode())
        os.write(main, b"sfkhebw\x7f\x7fWDQWd\r")
        shown += read_until(main, b"GOT")
        shown += read_until(main, b"\n")
    finally:
        os.close(main)
        child.wait(timeout=10)
    assert b"GOT 'sfkheWDQWd'" in shown
    # The bold and its reset go out (above), the marks do not.
    assert b"\x01" not in shown and b"\x02" not in shown
    # "› sfkhebw" ends at column 9: libedit never moves past column 10.
    columns = [int(n) for n in re.findall(rb"\x1b\[(\d+)G", shown)]
    assert columns and max(columns) <= 10


def test_run_turn_handles_interrupt_and_errors(ui: cli.TerminalUI) -> None:
    class Raises:
        def __init__(self, exc: BaseException) -> None:
            self.exc = exc
            self.settings = Settings()

        def run(self, text: str) -> str:
            raise self.exc

    assert cli.run_turn(Raises(KeyboardInterrupt()), "x", ui) is None
    assert cli.run_turn(Raises(ServerError("boom")), "x", ui) is None
    assert "(stopped)" in output(ui) and "boom" in output(ui)
    # Any other error is shown and the session goes on (#89).
    assert cli.run_turn(Raises(AttributeError("no strip")), "x", ui) is None
    assert "AttributeError: no strip (the conversation is kept)" in output(ui)
    assert "Set HEARTH_DEBUG_LOG to a file to record where it happened" in output(ui)


def test_one_shot_reports_an_unexpected_error_and_logs_where(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    log = tmp_path / "debug.log"
    monkeypatch.setenv("HEARTH_DEBUG_LOG", str(log))
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=fake_lemonade()),
    )

    def breaks(self: Agent, schemas: Any) -> Any:
        raise AttributeError("'list' object has no attribute 'strip'")

    monkeypatch.setattr(Agent, "_complete", breaks)
    assert cli.main(["-p", "hi", "--cwd", str(tmp_path)]) == 1
    text = capsys.readouterr().out
    assert "AttributeError: 'list' object has no attribute 'strip'" in text
    assert "the conversation is kept" not in text  # -p ends here
    assert f"Where it happened is in {log}." in text
    assert "Traceback" in log.read_text() and "in breaks" in log.read_text()


def test_the_debug_log_takes_an_error_with_any_character(
    tmp_path: Path, ui: cli.TerminalUI
) -> None:
    # An error while the turn's own error was written ended the session (#395).
    class Raises:
        settings = Settings(debug_log=tmp_path / "debug.log")

        def run(self, text: str) -> str:
            raise RuntimeError("cannot open caf\udce9.txt")

    assert cli.run_turn(Raises(), "x", ui) is None  # type: ignore[arg-type]
    assert "Where it happened is in" in output(ui)
    log = (tmp_path / "debug.log").read_text(encoding="utf-8")
    assert "RuntimeError: cannot open caf\\udce9.txt" in log


def test_an_unwritable_debug_log_does_not_end_the_session(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The client writes every request to the log, so a log in a missing
    # folder fails the turn; reporting that must not fail again.
    log = tmp_path / "missing" / "debug.log"
    monkeypatch.setenv("HEARTH_DEBUG_LOG", str(log))
    settings = Settings.from_env()
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    client = LemonadeClient(
        "http://localhost:13305/api/v1", transport=fake_lemonade(), debug_log=log
    )
    agent = Agent(
        client=client,
        settings=settings,
        policy=PermissionPolicy("ask"),
        cwd=tmp_path,
        ui=ui,
    )
    lines = iter(["first", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert cli.repl(agent, client, ui) == 0
    text = " ".join(output(ui).split())
    assert "FileNotFoundError" in text and "(the conversation is kept)" in text
    assert f"Could not write to {log}" in text


def test_the_session_goes_on_after_an_unexpected_error(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Before #89 a bug in one turn ended the session and lost the conversation.
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    agent, client = make_agent(settings, tmp_path, ui)
    calls = 0
    complete = agent._complete

    def breaks_once(schemas: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("bug")
        return complete(schemas)

    monkeypatch.setattr(agent, "_complete", breaks_once)
    lines = iter(["first", "second", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert cli.repl(agent, client, ui) == 0
    assert "RuntimeError: bug (the conversation is kept)" in output(ui)
    asked = [m["content"] for m in agent.messages if m["role"] == "user"]
    assert asked[:2] == ["first", "second"]
    assert agent.messages[-1]["role"] == "assistant"


@pytest.mark.parametrize(
    ("line", "broken", "asked"),
    [
        ("/memory", "show_memory", ["hi"]),
        ("/voice", "start_voice", ["hi"]),
        ("/image a.png what is it?", "attach_image", ["hi"]),
        # A message goes without the image, as when it can't be attached.
        ("look at a.png", "image_paths", ["look at a.png", "hi"]),
    ],
)
def test_the_session_goes_on_after_a_command_that_fails(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
    line: str,
    broken: str,
    asked: list[str],
) -> None:
    # Only a turn's errors were caught, so one in a command ended the chat (#526).
    def breaks(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("bug")

    monkeypatch.setattr(cli, broken, breaks)
    settings.debug_log = log = tmp_path / "debug.log"
    agent, client = make_agent(settings, tmp_path, ui)
    lines = iter([line, "hi", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    code = cli.repl(agent, client, ui)
    assert code == 0
    assert "TypeError: bug (the conversation is kept)" in output(ui)
    assert f"Where it happened is in {log}." in output(ui)
    assert "in breaks" in log.read_text(encoding="utf-8")
    assert [m["content"] for m in agent.messages if m["role"] == "user"] == asked


def test_terminal_ui_rendering(ui: cli.TerminalUI) -> None:
    ui.reasoning("hmm")
    ui.text("\n\nAnswer")
    ui.end_message()
    ui.tool_start("bash", "ls   -la " + "x" * 200)
    ui.tool_end("bash", "one\ntwo\nthree", ok=True)
    ui.tool_end("bash", "Error: nope", ok=False)
    ui.notice("(Stopped after 25 steps.)")
    text = output(ui)
    assert text.endswith("(Stopped after 25 steps.)\n")
    assert "hmm\nAnswer\n" in text
    assert "● bash ls -la" in text and "..." in text
    assert "⎿ one (+2 lines)" in text
    assert "✗ Error: nope" in text


def test_tool_end_shows_each_fact_taken_out_of_memory(ui: cli.TerminalUI) -> None:
    # "I also have a cat named Milo" took Luna out of memory, and the user saw
    # only "Remembered: ... (+1 lines)" (#229).
    ui.tool_end(
        "remember",
        "Remembered: Has a cat named Milo\nForgot: Has a cat named Luna (2026-12-01)",
        ok=True,
    )
    assert output(ui) == (
        "  ⎿ Remembered: Has a cat named Milo\n    Forgot: Has a cat named Luna (2026-12-01)\n"
    )
    # A hint is still behind the count; each copy of a fact forgotten is shown.
    ui.out = io.StringIO()
    ui.tool_end("remember", "Remembered: Uses pnpm\nAn older fact is ...", ok=True)
    ui.tool_end(
        "forget",
        "Forgot: Uses npm (2026-12-01)\nForgot: Uses npm (2026-12-05)",
        ok=True,
    )
    assert output(ui) == (
        "  ⎿ Remembered: Uses pnpm (+1 lines)\n"
        "  ⎿ Forgot: Uses npm (2026-12-01)\n"
        "    Forgot: Uses npm (2026-12-05)\n"
    )
    # Only for the memory tools, and escaped as the first line is (#158).
    ui.out = io.StringIO()
    ui.tool_end("bash", "notes\nForgot: milk", ok=True)
    ui.tool_end("remember", "Remembered: x\nForgot: \x1b[2Jy", ok=True)
    assert output(ui) == (
        "  ⎿ notes (+1 lines)\n  ⎿ Remembered: x\n    Forgot: \\x1b[2Jy\n"
    )


@pytest.mark.parametrize(
    ("tool", "where"),
    [
        ("glob", "before every file was looked at"),
        ("grep", "before every file was looked at"),
        ("grep", "in app.js, where this pattern is too slow"),
    ],
)
def test_tool_end_shows_that_a_search_was_cut_short(
    ui: cli.TerminalUI, tool: str, where: str
) -> None:
    # "No files matched. (+1 lines)" looked as if every folder had been searched
    # (#466). A line about a call made again can follow the note.
    note = f"Not complete: stopped after 20 seconds, {where}."
    for_the_model = "What is not shown here may still exist."
    ui.tool_end(tool, f"No files matched.\n{note} {for_the_model}", ok=True)
    ui.tool_end(tool, f"a.pdf\nb.pdf\n{note} {for_the_model}\n(The same.)", ok=True)
    ui.tool_end("bash", f"a.pdf\n{note}", ok=True)
    assert output(ui) == (
        f"  ⎿ No files matched.\n    {note}\n"
        f"  ⎿ a.pdf (+2 lines)\n    {note}\n"
        "  ⎿ a.pdf (+1 lines)\n"
    )


def test_tool_start_shows_control_characters(ui: cli.TerminalUI) -> None:
    ui.tool_start("bash", "rm -rf ~/work #   \rls\x1b[1A")
    text = output(ui)
    assert "\r" not in text and "\x1b" not in text
    assert "● bash rm -rf ~/work # \\rls\\x1b[1A\n" in text


@pytest.mark.parametrize(
    ("first_line", "shown"),
    [
        ("\x1b[2Jcleared", "\\x1b[2Jcleared"),
        ("\x1b]0;title\x07 done", "\\x1b]0;title\\x07 done"),
        ("rm -rf ~/work\rls", "rm -rf ~/work\\rls"),
        ("\x9b2Jcleared", "\\x9b2Jcleared"),
        ("4.0K\tnotes.md", "4.0K    notes.md"),  # a tab, as a terminal shows it
        ("one\r", "one"),  # a line that ends \r\n
    ],
)
def test_tool_end_shows_control_characters(
    ui: cli.TerminalUI, first_line: str, shown: str
) -> None:
    # The preview is the first line of a command's output, a file or a web
    # page: the terminal must show what it holds, not act on it (#158).
    ui.tool_end("bash", first_line + "\nmore", ok=True)
    text = output(ui)
    assert not CONTROLS.search(text)
    assert f"⎿ {shown} (+1 lines)\n" in text


def test_tool_end_cuts_a_long_first_line_before_and_after_escaping(
    ui: cli.TerminalUI,
) -> None:
    ui.tool_end("bash", "\x1b" * 500, ok=False)
    assert output(ui) == "  ✗ " + ("\\x1b" * 28)[:110] + "\n"


def test_replies_and_notices_show_control_characters(ui: cli.TerminalUI) -> None:
    # A reply, a todo, a server's error or `hearth serve`'s log line can hold
    # an escape sequence as a tool's result can (#158). What a reply may well
    # hold stays: tabs, a no-break space, an emoji joined by zero-width joiners.
    family = "\U0001f468\u200d\U0001f469\u200d\U0001f467"
    ui.reasoning("hmm\x1b[2J")
    ui.text(f"Done\x1b]52;c;aGk=\x07:\r\n\ta\xa0b {family}")
    ui.end_message()
    ui.info("[ ] a todo\x1b[1A\nand its second line")
    ui.warn("a warning\x9b2J")
    ui.error("the server said \x1b[31mno\r")
    text = output(ui)
    assert not CONTROLS.search(text)
    assert text == (
        "hmm\\x1b[2J\n"
        f"Done\\x1b]52;c;aGk=\\x07:\n\ta\xa0b {family}\n"
        "[ ] a todo\\x1b[1A\nand its second line\n"
        "a warning\\x9b2J\n"
        "the server said \\x1b[31mno\\r\n"
    )


def test_confirm_prompt(ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    assert ui.confirm(BashTool(), {"command": "make test"}) == "y"
    assert "make test" in output(ui)
    assert ui.confirm(WriteFileTool(), {"path": "a", "content": "z" * 300}) == "y"
    assert '"path": "a"' in output(ui) and "..." in output(ui)


def test_eof_at_the_confirm_prompt_is_a_no_only_from_a_terminal(
    ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ctrl-D at a terminal is the user saying no, which ends the turn (#230).
    # Piped input that has run out, as with `cat log | hearth -p`, has nobody
    # behind it: the call is refused, and the turn goes on.
    def eof(prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    policy = PermissionPolicy("ask", confirm=ui.confirm)
    command = {"command": "make test"}

    monkeypatch.setattr(sys, "stdin", Terminal(""))
    assert ui.confirm(BashTool(), command) == "n"
    assert policy.check(BashTool(), command).declined

    for piped in (as_stdin(b"error: no such file\n"), None):
        monkeypatch.setattr(sys, "stdin", piped)
        assert ui.confirm(BashTool(), command) is None
        refused = policy.check(BashTool(), command)
        assert (refused.allowed, refused.declined) == (False, False)
        assert refused.reason == NO_WAY_TO_ASK


def test_confirm_prompt_says_where_a_search_query_goes(
    ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    backend = search_backend("localhost:8888")
    assert backend is not None
    assert ui.confirm(WebSearchTool(backend), {"query": "hearth"}) == "n"
    shown = output(ui)
    assert shown.startswith("\nAllow web_search?\n") and '"hearth"' in shown
    assert shown.endswith(
        "\n  The query goes to SearXNG at localhost:8888, which passes it on to "
        "search engines such as Google and Bing.\n"
    )


def test_confirm_prompt_shows_control_characters(
    ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A carriage return would put "ls -la" over the rm, and an escape
    # sequence could recolour or move it: the prompt shows them instead (#90).
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    command = "rm -rf ~/work #" + " " * 80 + "\rls -la\x1b[2K\x1b]0;x\x07"
    ui.confirm(BashTool(), {"command": command})
    text = output(ui)
    assert "\r" not in text and "\x1b" not in text and "\x07" not in text
    assert "rm -rf ~/work #" + " " * 80 + "\\rls -la\\x1b[2K\\x1b]0;x\\x07" in text


def test_visible_escapes_what_a_terminal_would_not_show() -> None:
    assert cli._visible("make test 'a\\nb'") == "make test 'a\\nb'"
    # A backslash is doubled once anything is escaped, so \n means a newline.
    assert cli._visible("printf 'a\\nb'\nrm x") == "printf 'a\\\\nb'\\nrm x"
    assert cli._visible("a\tb\x00c\x7fd\x85e") == "a\\tb\\x00c\\x7fd\\x85e"
    # A right-to-left override, a zero-width space, a tag character, a line
    # separator and a no-break space would reorder, hide or disguise text.
    assert cli._visible("ls ‮abc ​\U000e0041 \xa0") == (
        "ls \\u202eabc \\u200b\\U000e0041\\u2028\\xa0"
    )
    assert cli._visible("héllo → wörld 日本") == "héllo → wörld 日本"


def test_color_codes() -> None:
    style = cli.Style(True)
    assert style.green("x") == "\033[32mx\033[0m"
    assert cli.Style(False).green("x") == "x"


def test_output_is_utf8_when_redirected(monkeypatch: pytest.MonkeyPatch) -> None:
    # Sent to a file or pipe on Windows, Python writes cp1252, and hearth-bench
    # stopped at the first ✗ it printed, before it saved its results.
    out, err = io.BytesIO(), io.BytesIO()
    for name, buffer in (("stdout", out), ("stderr", err)):
        stream = io.TextIOWrapper(buffer, encoding="cp1252", newline="\n")
        monkeypatch.setattr(f"sys.{name}", stream)
    with pytest.raises(UnicodeEncodeError):
        print("✗", flush=True)
    cli.write_utf8()
    print("● read_file ⎿ ✗", flush=True)
    print("✗", file=sys.stderr, flush=True)
    assert out.getvalue().endswith("● read_file ⎿ ✗\n".encode())
    assert err.getvalue() == "✗\n".encode()


@pytest.mark.parametrize("errors", ["strict", "surrogateescape"])
def test_output_takes_what_utf8_has_no_bytes_for(
    monkeypatch: pytest.MonkeyPatch, errors: str
) -> None:
    # On Linux standard output is UTF-8 already, and strict or, in some
    # locales, nearly so. Hearth ended at once in a folder whose name is not
    # UTF-8, and half an emoji in a reply ended the turn (#395).
    out, err = io.BytesIO(), io.BytesIO()
    for name, buffer, how in (
        ("stdout", out, errors),
        ("stderr", err, "backslashreplace"),
    ):
        stream = io.TextIOWrapper(buffer, encoding="utf-8", errors=how, newline="\n")
        monkeypatch.setattr(f"sys.{name}", stream)
    cli.write_utf8()
    cli.TerminalUI(color=False).info("Working in caf\udce9 \ud83d 😀")
    print("caf\udce9", file=sys.stderr, flush=True)
    assert out.getvalue() == "Working in caf? ? 😀\n".encode()
    assert err.getvalue() == b"caf\\udce9\n"


def test_a_typed_byte_that_is_not_utf8_does_not_end_the_session(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient(
            "http://lemonade.test/v1", transport=fake_lemonade(asked=asked)
        ),
    )
    typed = io.BytesIO(b"read caf\xe9.txt\nthanks\n")
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(typed, encoding="utf-8"))
    assert cli.main(["--cwd", str(tmp_path)]) == 0
    # On Windows such a line is in the system's code page (#401).
    name = "caf\ufffd.txt"
    if os.name == "nt":
        name = b"caf\xe9.txt".decode(locale.getencoding(), "replace")
    assert asked == [f"read {name}", "thanks"]


# Messages of several lines (#162)


class Keyboard:
    """What input() gives at a terminal: typed lines, and pastes.

    A str is a line typed on its own. A list is lines pasted together: once
    the first has been read, the others are waiting already.
    """

    def __init__(self, *arrivals: str | list[str]) -> None:
        self.arrivals = [[a] if isinstance(a, str) else list(a) for a in arrivals]
        self.prompts: list[str] = []

    def input(self, prompt: str = "") -> str:
        self.prompts.append(prompt)
        while self.arrivals and not self.arrivals[0]:
            self.arrivals.pop(0)
        if not self.arrivals:
            raise EOFError
        return self.arrivals[0].pop(0)

    def waiting(self) -> bool:
        return bool(self.arrivals and self.arrivals[0])


def at_keyboard(
    monkeypatch: pytest.MonkeyPatch, *arrivals: str | list[str]
) -> Keyboard:
    keyboard = Keyboard(*arrivals)
    monkeypatch.setattr("builtins.input", keyboard.input)
    monkeypatch.setattr(cli, "lines_waiting", keyboard.waiting)
    return keyboard


@pytest.mark.parametrize(
    ("arrivals", "message", "as_typed"),
    [
        (["hello"], "hello", True),
        (["/help"], "/help", True),
        # A block runs from a line that is only """ to the next one.
        (['"""', "first", "", "third", '"""', "next"], "first\n\nthird", False),
        ([' """ ', "first", '""" '], "first", False),
        (['"""', '"""'], "", False),
        (['"""', "ends in a backslash \\", "a/path\\", '"""'], None, False),
        # A line that ends in a backslash goes on in the next.
        (["one \\", "two", "next"], "one \ntwo", False),
        (["one\\", "two\\", "three"], "one\ntwo\nthree", False),
        (["one\\", ""], "one\n", False),
        # The input ends inside a message: what there is of it is the message.
        (['"""', "first", "second"], "first\nsecond", False),
        (['"""'], "", False),
        (["one\\", "two\\"], "one\ntwo", False),
        (["one\\"], "one", True),
    ],
)
def test_read_message_takes_blocks_and_continued_lines(
    monkeypatch: pytest.MonkeyPatch,
    arrivals: list[str],
    message: str | None,
    as_typed: bool,
) -> None:
    at_keyboard(monkeypatch, *arrivals)
    if message is None:  # a block keeps its lines as they are
        message = "\n".join(arrivals[1:-1])
    assert cli.read_message("> ") == (message, as_typed)


def test_read_message_raises_eof_when_no_message_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at_keyboard(monkeypatch)
    with pytest.raises(EOFError):
        cli.read_message("> ")


@pytest.mark.parametrize(
    ("arrivals", "message"),
    [
        # Lines pasted together are one message, and so are not five turns.
        ([["one", "two", "three", "four", "five"]], "one\ntwo\nthree\nfour\nfive"),
        ([["one", "two"], "next"], "one\ntwo"),
        # A pasted command keeps the backslashes that continue its lines.
        (
            [["curl -X POST \\", "  -H 'a: b' \\", "  https://x"]],
            "curl -X POST \\\n  -H 'a: b' \\\n  https://x",
        ),
        # A paste whose last line ends in a backslash goes on as a typed one does.
        ([["one", "two\\"], "three"], "one\ntwo\nthree"),
        # Pasted code may hold a docstring: only a """ that nothing follows
        # closes the block.
        (
            ['"""', ["x = 1", '"""', "Doc.", '"""', "y = 2"], '"""'],
            'x = 1\n"""\nDoc.\n"""\ny = 2',
        ),
        (['"""', ["x = 1", '"""']], "x = 1"),
        # An indented """ is never the end of a block, typed or pasted.
        (
            ['"""', "def f():", '    """', "    Doc.", '    """', '"""'],
            'def f():\n    """\n    Doc.\n    """',
        ),
    ],
)
def test_read_message_takes_a_paste_as_one_message(
    monkeypatch: pytest.MonkeyPatch, arrivals: list[str | list[str]], message: str
) -> None:
    at_keyboard(monkeypatch, *arrivals)
    assert cli.read_message("> ") == (message, False)


def test_read_message_prompts_for_the_lines_after_the_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keyboard = at_keyboard(monkeypatch, '"""', "first", '"""')
    cli.read_message("> ", "… ")
    assert keyboard.prompts == ["> ", "… ", "… "]

    keyboard = at_keyboard(monkeypatch, "one\\", "two")
    cli.read_message("> ", "… ")
    assert keyboard.prompts == ["> ", "… "]

    # Pasted lines are shown as they were pasted, with nothing before them.
    keyboard = at_keyboard(monkeypatch, ["one", "two", "three"])
    cli.read_message("> ", "… ")
    assert keyboard.prompts == ["> ", "", ""]


def test_read_message_takes_its_own_check_for_waiting_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = iter(["one", "two", "three"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    answers = iter([True, False])
    assert cli.read_message("> ", waiting=lambda: next(answers)) == ("one\ntwo", False)


def users(agent: Agent) -> list[str]:
    return [m["content"] for m in agent.messages if m["role"] == "user"]


def test_repl_sends_a_block_and_a_continued_line_as_one_message_each(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    at_keyboard(
        monkeypatch,
        '"""',
        "Here is the error:",
        "",
        "  File x.py, line 3",
        '"""',
        "and then \\",
        "this",
        "/exit",
    )
    assert cli.repl(agent, client, ui) == 0
    assert users(agent) == [
        "Here is the error:\n\n  File x.py, line 3",
        "and then \nthis",
    ]


def test_repl_takes_a_block_or_a_paste_that_starts_with_a_slash_as_a_message(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    at_keyboard(
        monkeypatch,
        ['"""', "/etc/hosts", "is this file right?", '"""'],
        ["/help me read this", "127.0.0.1 localhost"],
        ['"""', "/exit", '"""'],
        "/help",
        "/exit",
        "not reached",
    )
    assert cli.repl(agent, client, ui) == 0
    assert users(agent) == [
        "/etc/hosts\nis this file right?",
        "/help me read this\n127.0.0.1 localhost",
        "/exit",
    ]
    text = output(ui)
    assert "Unknown command" not in text
    assert text.count("Commands:") == 1  # the /help typed on its own


def test_repl_sends_nothing_for_an_empty_block(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    at_keyboard(monkeypatch, '"""', "  ", '"""', "/exit")
    assert cli.repl(agent, client, ui) == 0
    assert users(agent) == []


def test_repl_sends_an_unclosed_block_when_the_input_ends(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    at_keyboard(monkeypatch, '"""', "first", "second")
    assert cli.repl(agent, client, ui) == 0
    assert users(agent) == ["first\nsecond"]
    assert "Hello from the NPU" in output(ui)


def test_repl_drops_a_block_that_ctrl_c_stops(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    lines = iter(['"""', "first", KeyboardInterrupt(), "hello", "/exit"])

    def read(prompt: str = "") -> str:
        line = next(lines)
        if isinstance(line, BaseException):
            raise line
        return line

    monkeypatch.setattr("builtins.input", read)
    monkeypatch.setattr(cli, "lines_waiting", lambda: False)
    assert cli.repl(agent, client, ui) == 0
    assert users(agent) == ["hello"]


def test_help_says_how_to_write_several_lines(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    assert cli.handle_command("/help", agent, client, ui)
    text = output(ui)
    assert "end a line with \\ to go on in the next" in text
    assert 'between two lines of """' in text


def test_lines_waiting_is_false_when_input_is_no_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Piped lines stay a line to a turn: `printf '/help\n/exit\n' | hearth`.
    monkeypatch.setattr(sys, "stdin", io.StringIO("one\ntwo\n"))
    assert cli.lines_waiting() is False
    monkeypatch.setattr(sys, "stdin", None)  # as under pythonw on Windows
    assert cli.lines_waiting() is False


@pytest.mark.skipif(os.name == "nt", reason="needs a pseudo-terminal")
def test_lines_waiting_sees_a_line_that_is_there_already(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pty

    keys, terminal = pty.openpty()
    try:
        with os.fdopen(terminal) as stdin:
            monkeypatch.setattr(sys, "stdin", stdin)
            assert cli.lines_waiting() is False
            os.write(keys, b"pasted\n")
            assert cli.lines_waiting() is True
        assert cli.lines_waiting() is False  # closed
    finally:
        os.close(keys)


class ConsoleInput(io.StringIO):
    """Standard input that says it is a terminal, as the Windows console does."""

    def isatty(self) -> bool:
        return True


def test_lines_waiting_asks_the_windows_console(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # On Windows select does not take the console, so a paste was read a line
    # to a turn there (#188). The console is asked for keys not read yet.
    monkeypatch.setattr(sys, "stdin", ConsoleInput())
    monkeypatch.setattr(cli, "console_key_waiting", lambda: True)
    assert cli.lines_waiting(windows=True) is True
    monkeypatch.setattr(cli, "console_key_waiting", lambda: False)
    assert cli.lines_waiting(windows=True) is False
    # Lines piped in stay a line to a turn there too.
    monkeypatch.setattr(sys, "stdin", io.StringIO("one\ntwo\n"))
    monkeypatch.setattr(cli, "console_key_waiting", lambda: True)
    assert cli.lines_waiting(windows=True) is False


def test_keys_waiting_waits_for_the_rest_of_a_paste() -> None:
    # The console's check looks once, and the rest of a paste can come a
    # moment after its first line, as through Windows Terminal's pipe.
    answers = iter([False, False, True])
    assert cli.keys_waiting(lambda: next(answers), wait=5) is True
    start = time.monotonic()
    assert cli.keys_waiting(lambda: False, wait=0.05) is False
    assert 0.05 <= time.monotonic() - start < 1


CONSOLE_SCRIPT = r"""
import ctypes, json, msvcrt, os, sys, threading, time, traceback
from ctypes import wintypes

from hearth import cli


class Key(ctypes.Structure):
    _fields_ = [("down", wintypes.BOOL), ("repeat", wintypes.WORD),
                ("vk", wintypes.WORD), ("scan", wintypes.WORD),
                ("char", wintypes.WCHAR), ("state", wintypes.DWORD)]


class Record(ctypes.Structure):
    _fields_ = [("type", wintypes.WORD), ("key", Key)]


def press(text):
    # Key presses into this process's console, as the console's own paste
    # makes them: a press and a release for each character, Enter as "\r".
    records = []
    for char in text:
        vk = 0x0D if char == "\r" else ctypes.windll.user32.VkKeyScanW(ord(char)) & 0xFF
        for down in (True, False):
            records.append(Record(1, Key(down, 1, vk, 0, char, 0)))
    written = wintypes.DWORD()
    array = (Record * len(records))(*records)
    assert ctypes.windll.kernel32.WriteConsoleInputW(
        wintypes.HANDLE(msvcrt.get_osfhandle(0)), array, len(records),
        ctypes.byref(written),
    ), ctypes.WinError()


def keys():
    time.sleep(0.3)
    press("one\rtwo\rthree\r")  # a paste
    time.sleep(1.5)
    press("typed\r")  # a line typed on its own
    time.sleep(1.5)
    press("\x1a\r")  # Ctrl-Z: the input ends


# Started with a console of its own and pipes for its standard handles:
# read from the console, as Hearth does in one.
os.dup2(os.open("CONIN$", os.O_RDWR), 0)
os.dup2(os.open("CONOUT$", os.O_RDWR), 1)
sys.stdin = open(0, "r", closefd=False, encoding="utf-8")
sys.stdout = open(1, "w", closefd=False, encoding="utf-8")


def failed(args):
    # Without its keys the main thread would wait for input for ever.
    traceback.print_exception(args.exc_value, file=sys.stderr)
    os._exit(3)


threading.excepthook = failed
threading.Thread(target=keys, daemon=True).start()
messages = []
try:
    while True:
        messages.append(cli.read_message("> ", "... "))
except EOFError:
    pass
with open(sys.argv[1], "w", encoding="utf-8") as out:
    json.dump(messages, out)
"""


@pytest.mark.skipif(sys.platform != "win32", reason="needs the Windows console")
def test_a_paste_into_the_windows_console_is_one_message(tmp_path: Path) -> None:
    # The console reads a line when Enter comes and leaves the rest of the
    # paste in its input, where the check finds it (#188).
    script = tmp_path / "console.py"
    script.write_text(CONSOLE_SCRIPT, encoding="utf-8")
    result = tmp_path / "messages.json"
    child = subprocess.run(
        [sys.executable, str(script), str(result)],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert child.returncode == 0, child.stderr
    assert json.loads(result.read_text(encoding="utf-8")) == [
        ["one\ntwo\nthree", False],
        ["typed", True],
    ]


# Input piped to -p (#162)


def as_stdin(data: bytes, encoding: str = "cp1252") -> io.TextIOWrapper:
    """Standard input holding these bytes, with Windows' encoding by default."""
    return io.TextIOWrapper(io.BytesIO(data), encoding=encoding)


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


class Unreadable(io.StringIO):
    def read(self, size: int | None = -1) -> str:
        raise OSError("reading from stdin while output is captured")


@pytest.mark.parametrize(
    ("stream", "text"),
    [
        (None, ""),
        (Terminal("typed, not piped\n"), ""),
        (Unreadable(), ""),
        (as_stdin(b""), ""),
        (as_stdin(b"\n  error: no such file\n\n"), "error: no such file"),
        # UTF-8 whatever the system's encoding is, with or without a mark.
        (as_stdin("café ● 日本".encode()), "café ● 日本"),
        (as_stdin(b"\xef\xbb\xbfcaf\xc3\xa9\r\n"), "café"),
        # Windows PowerShell's > writes UTF-16 with a byte order mark.
        (as_stdin("café\r\nline 2\r\n".encode("utf-16")), "café\r\nline 2"),
        (as_stdin(b"\xfe\xff" + "café".encode("utf-16-be")), "café"),
        # Bytes that are no text are shown as such, not a reason to stop. On
        # Windows they are taken for the system's code page (#401).
        (
            as_stdin(b"ok \xff\xfa end"),
            b"ok \xff\xfa end".decode(locale.getencoding(), "replace")
            if os.name == "nt"
            else "ok �� end",
        ),
        # A stand-in with no bytes under it gives its text.
        (io.StringIO("plain text\n"), "plain text"),
    ],
)
def test_piped_input(stream: TextIO | None, text: str) -> None:
    assert cli.piped_input(stream) == text


def test_with_piped_input_puts_the_request_after_the_text() -> None:
    assert cli.with_piped_input("why did this fail?", "") == "why did this fail?"
    assert cli.with_piped_input("why did this fail?", "line 1\nline 2") == (
        "Input piped in with the request:\n"
        "```\nline 1\nline 2\n```\n\n"
        "why did this fail?"
    )


def test_with_piped_input_fences_text_that_holds_a_fence() -> None:
    piped = "# Notes\n```python\nprint(1)\n```\nand ````four````"
    prompt = cli.with_piped_input("summarize", piped)
    assert prompt == (
        f"Input piped in with the request:\n`````\n{piped}\n`````\n\nsummarize"
    )


def test_main_one_shot_adds_piped_input_to_the_prompt(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    asked: list[str] = []
    lemonade = fake_lemonade(asked=asked)
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=lemonade),
    )
    log = "Traceback (most recent call last):\n  café.py, line 3\nKeyError: 'x'\n"
    monkeypatch.setattr(sys, "stdin", as_stdin(log.encode()))
    assert cli.main(["-p", "why did this fail?", "--cwd", str(tmp_path)]) == 0
    assert asked == [
        "Input piped in with the request:\n"
        f"```\n{log.strip()}\n```\n\n"
        "why did this fail?"
    ]
    out = capsys.readouterr().out
    assert "Hello from the NPU" in out
    assert "piped input" not in out


def test_main_one_shot_cuts_long_piped_input_and_says_so(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    asked: list[str] = []
    lemonade = fake_lemonade(asked=asked)
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=lemonade),
    )
    log = "start of the log\n" + "x" * 20_000 + "\nthe error is at the end"
    monkeypatch.setattr(sys, "stdin", as_stdin(log.encode()))
    assert cli.main(["-p", "why did this fail?", "--cwd", str(tmp_path)]) == 0
    [prompt] = asked
    assert prompt.startswith(
        "Input piped in with the request:\n```\nstart of the log\n"
    )
    assert prompt.endswith("\nthe error is at the end\n```\n\nwhy did this fail?")
    assert f"[{len(log) - 6_000} characters omitted]" in prompt
    assert len(prompt) < 6_200
    assert (
        f"(The piped input is {len(log):,} characters long. The model gets 6,000 "
        "of them, from its start and its end.)"
    ) in capsys.readouterr().out


def test_main_one_shot_without_piped_input_sends_the_prompt_alone(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    asked: list[str] = []
    lemonade = fake_lemonade(asked=asked)
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=lemonade),
    )
    monkeypatch.setattr(sys, "stdin", Terminal("y\n"))
    assert cli.main(["-p", "hi", "--cwd", str(tmp_path)]) == 0
    assert asked == ["hi"]


def test_piped_input_in_the_code_page_is_read_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # As `type notes.txt | hearth -p "sum it up"` sends an older file.
    on_windows(monkeypatch, "cp1252")
    data = "● café\r\n".encode() + "“café”\r\n".encode("cp1252")
    assert cli.piped_input(as_stdin(data)) == "● café\r\n“café”"


@pytest.mark.parametrize("code_page", ["cp1252", "cp932"])
@pytest.mark.parametrize(
    ("data", "text"),
    [
        # `head -c`: the last line can be a short one.
        ("ok\n東京都".encode()[:-1], "ok\n東京\ufffd"),
        ("Un café crème".encode()[:-3], "Un café cr\ufffd"),
        # `tail -c`, and a stray byte in a long line.
        ("東京都の天気は晴れです。".encode()[2:], "\ufffd京都の天気は晴れです。"),
        (b"\xff".join(["東京都の天気".encode()] * 2), "東京都の天気\ufffd東京都の天気"),
    ],
)
def test_piped_utf8_with_a_character_cut_in_two_is_still_utf8(
    monkeypatch: pytest.MonkeyPatch, code_page: str, data: bytes, text: str
) -> None:
    # One bad byte had its whole line read in the code page, and garbled.
    on_windows(monkeypatch, code_page)
    assert cli.piped_input(as_stdin(data)) == text


@pytest.mark.parametrize("end", ["", "\n"])
@pytest.mark.parametrize(
    ("code_page", "line"),
    [
        ("cp1252", "Un café"),
        # The first two bytes are a character of UTF-8 too.
        ("cp949", "찾기"),
        ("cp936", "一次"),
        # All but the first byte are UTF-8.
        ("cp932", "どれか"),
    ],
)
def test_a_short_piped_line_in_the_code_page_is_not_taken_for_utf8(
    monkeypatch: pytest.MonkeyPatch, code_page: str, line: str, end: str
) -> None:
    on_windows(monkeypatch, code_page)
    data = f"{line}{end}".encode(code_page)
    assert cli.piped_input(as_stdin(data)) == line


# Lines piped in without -p (#401)


class Pipe(io.RawIOBase):
    """A pipe that hands over at most step bytes at each read."""

    def __init__(self, data: bytes, step: int) -> None:
        self.data, self.step = data, step

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        chunk = self.data[: min(self.step, len(buffer))]
        self.data = self.data[len(chunk) :]
        buffer[: len(chunk)] = chunk
        return len(chunk)


def pipe_in(
    monkeypatch: pytest.MonkeyPatch, data: bytes, step: int = io.DEFAULT_BUFFER_SIZE
) -> None:
    """Pipe data to Hearth where Python reads a pipe as cp1252."""
    stream = io.TextIOWrapper(io.BufferedReader(Pipe(data, step)), encoding="cp1252")
    monkeypatch.setattr(sys, "stdin", stream)


def on_windows(monkeypatch: pytest.MonkeyPatch, code_page: str) -> None:
    """Decode lines as on Windows with this code page, on any system."""
    monkeypatch.setattr("locale.getencoding", lambda: code_page)
    monkeypatch.setattr(cli, "decode_line", partial(cli.decode_line, windows=True))


@pytest.fixture
def asked(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What main() sends to a fake Lemonade: the last message of each request."""
    asked: list[str] = []
    lemonade = fake_lemonade(asked=asked)
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=lemonade),
    )
    return asked


@pytest.mark.parametrize("step", [1, io.DEFAULT_BUFFER_SIZE])
@pytest.mark.parametrize(
    ("mark", "encoding"),
    [
        (b"", "utf-8"),
        (codecs.BOM_UTF8, "utf-8"),
        # What Windows PowerShell's > writes, and the other byte order.
        (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
    ],
)
def test_piped_lines_are_read_whatever_the_systems_encoding(
    settings: Settings,
    asked: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mark: bytes,
    encoding: str,
    step: int,
) -> None:
    # `Résumé` reached the model as `RÃ©sumÃ©`, and the closing curly quote,
    # whose last byte is nothing in cp1252, ended the session. In UTF-16, both
    # bytes of the ਊ are those of a line break. The long line ends in a later
    # read than it starts in.
    lines = ["Résumé", "the “end”", "日本 ● ਊ", "é" * 9_000, "thanks"]
    data = mark + "".join(f"{line}\r\n" for line in lines).encode(encoding)
    pipe_in(monkeypatch, data, step)
    assert cli.main(["--cwd", str(tmp_path)]) == 0
    assert asked == lines
    [path] = sessions.files(settings.sessions_path)
    messages = sessions.load(path).messages
    assert [m["content"] for m in messages if m["role"] == "user"] == lines


@pytest.mark.parametrize(
    ("code_page", "line"),
    [
        ("cp1252", "the “café”"),
        # The second byte of 表 and of ソ is a backslash's.
        ("cp932", "表示 ソフト ソ"),
    ],
)
def test_a_piped_line_that_is_not_utf8_is_in_the_code_page_on_windows(
    asked: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code_page: str,
    line: str,
) -> None:
    # As `type notes.txt | hearth` sends it. The lines around it stay UTF-8.
    on_windows(monkeypatch, code_page)
    data = b"\n".join(["● one".encode(), line.encode(code_page), "● two".encode()])
    pipe_in(monkeypatch, data)
    assert cli.main(["--cwd", str(tmp_path)]) == 0
    assert asked == ["● one", line, "● two"]


def test_a_byte_that_no_encoding_has(monkeypatch: pytest.MonkeyPatch) -> None:
    line = b"caf\xe9 \x9d\n"
    # As Python gives it in a file's name (#395).
    kept = cli.decode_line(line, "surrogateescape", windows=False)
    assert kept == "caf\udce9 \udc9d\n"
    monkeypatch.setattr("locale.getencoding", lambda: "cp1252")
    assert cli.decode_line(line, "surrogateescape", windows=True) == "café \ufffd\n"
    cut = "東京".encode()[:-1]
    assert cli.decode_line(cut, "surrogateescape", windows=True) == "東\ufffd"


def test_a_byte_order_mark_counts_only_at_the_start() -> None:
    late = cli.PipedDecoder("replace")
    assert late.decode(b"one\n") == "one\n"
    line = codecs.BOM_UTF16_LE + b"two\n"
    assert late.decode(line) == cli.decode_line(line, "replace")
    wide = cli.PipedDecoder("replace")
    assert wide.decode("\ufeffone\n".encode("utf-16-le")) == "one\n"
    assert wide.decode("\ufefftwo\n".encode("utf-16-le")) == "\ufefftwo\n"


PIPED_SCRIPT = """
import sys

from hearth import cli
from hearth.llm import LemonadeClient
from tests.test_assistant_cli import fake_lemonade

asked = []
lemonade = fake_lemonade(asked=asked)
cli.connect = lambda s: LemonadeClient("http://lemonade.test/v1", transport=lemonade)
code = cli.main([])
print("ASKED", ascii(asked))
sys.exit(code)
"""


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le"])
def test_a_program_can_wait_for_each_answer_before_it_writes(
    settings: Settings, tmp_path: Path, encoding: str
) -> None:
    # The pipe stays open all the while. Read before the prompt is there, or
    # for more than one line, it would leave both sides waiting for ever.
    script = tmp_path / "piped.py"
    script.write_text(PIPED_SCRIPT, encoding="utf-8")
    root = str(Path(__file__).parents[1])
    child = subprocess.Popen(
        [sys.executable, str(script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=tmp_path,
        # A pipe is cp1252 on every system then, as it is on Windows.
        env={**os.environ, "PYTHONPATH": root, "PYTHONIOENCODING": "cp1252"},
    )
    assert child.stdin and child.stdout
    stop = threading.Timer(60, child.kill)
    stop.start()
    prompt = "› ".encode()
    mark = "\ufeff" if encoding == "utf-16-le" else ""
    lines = ["Résumé", "the “end”", "thanks"]
    try:
        for number, line in enumerate(lines):
            shown = b""
            while not shown.endswith(prompt) and (byte := child.stdout.read(1)):
                shown += byte
            assert shown.endswith(prompt), (line, shown.decode())
            assert (b"Hello from the NPU" in shown) == (number > 0)
            child.stdin.write(f"{mark}{line}\r\n".encode(encoding))
            child.stdin.flush()
            mark = ""
        rest = child.communicate()[0].decode()
    finally:
        stop.cancel()
        child.kill()
    assert child.returncode == 0, rest
    assert f"ASKED {ascii(lines)}" in rest


def test_piped_input_is_not_read_before_a_line_is_asked_for(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `hearth --doctor` can be started with a pipe that nobody writes to.
    class Silent(Pipe):
        def readinto(self, buffer: Any) -> int:
            raise AssertionError("standard input was read")

    silent = io.TextIOWrapper(io.BufferedReader(Silent(b"", 1)), encoding="cp1252")
    monkeypatch.setattr(sys, "stdin", silent)
    monkeypatch.setattr(cli, "doctor", lambda settings, ui: 0)
    assert cli.main(["--doctor"]) == 0


def test_piped_lines_answer_what_hearth_asks(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The --resume menu, a permission question and the messages each take
    # their line from the same pipe.
    asked: list[str] = []
    plain = fake_lemonade(asked=asked)
    note = json.dumps({"path": "note.txt", "content": "hi"})
    write = {
        "index": 0,
        "id": "c1",
        "function": {"name": "write_file", "arguments": note},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        answer = plain.handle_request(request)
        chat = request.url.path.endswith("/chat/completions")
        if not chat or asked[-1] != "Write a note":
            return answer
        chunk = {"choices": [{"index": 0, "delta": {"tool_calls": [write]}}]}
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\n")

    lemonade = httpx.MockTransport(handler)
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=lemonade),
    )
    pipe_in(monkeypatch, b"hello\n")
    assert cli.main(["--cwd", str(tmp_path)]) == 0
    pipe_in(monkeypatch, "1\r\nWrite a note\r\ny\r\nthanks\r\n".encode("utf-16"))
    assert cli.main(["--cwd", str(tmp_path), "--resume"]) == 0
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "hi"
    [path] = sessions.files(settings.sessions_path)
    messages = sessions.load(path).messages
    texts = [m["content"] for m in messages if m["role"] == "user"]
    assert texts == ["hello", "Write a note", "thanks"]


def test_piped_lines_fill_in_a_form(
    ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipe_in(monkeypatch, "Zoë\r\ny\r\n".encode("utf-16"))
    cli.set_up_stdin()
    form = Form("srv", "book", "Who for?", (FormField("name", "Name", "text"),))
    assert ui.ask_form(form) == {"name": "Zoë"}


def test_a_terminal_keeps_its_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    class Typed(io.TextIOWrapper):
        def isatty(self) -> bool:
            return True

    stream = Typed(io.BytesIO(b"caf\xe9\n"), encoding="cp1252")
    monkeypatch.setattr(sys, "stdin", stream)
    cli.set_up_stdin()
    assert sys.stdin is stream and stream.encoding == "cp1252"
    assert stream.readline() == "café\n"


def test_main_without_a_real_standard_input(
    asked: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("Résumé\nthanks\n"))
    assert cli.main(["--cwd", str(tmp_path)]) == 0
    assert asked == ["Résumé", "thanks"]
    # None at all, as with `hearth <&-`: input() raised "lost sys.stdin".
    for args in ([], ["-p", "hi"]):
        monkeypatch.setattr(sys, "stdin", None)
        assert cli.main(["--cwd", str(tmp_path), *args]) == 0
    assert asked == ["Résumé", "thanks", "hi"]


# -- reminders (#166) ----------------------------------------------------------


def _set(settings: Settings, text: str, minutes: float) -> None:
    from datetime import datetime, timedelta

    from hearth import reminders

    at = datetime.now().astimezone()
    due = at + timedelta(minutes=minutes)
    reminders.add(settings.reminders_path, text, due, "", at)


def test_reminders_that_came_due_while_closed_show_at_startup(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hearth import reminders

    _set(settings, "call the dentist", -180)
    _set(settings, "later", 60)
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    agent, client = make_agent(settings, tmp_path, ui)
    monkeypatch.setattr("builtins.input", lambda prompt="": "/exit")
    assert cli.repl(agent, client, ui) == 0
    assert "Reminder: call the dentist (due " in output(ui)
    # Shown once: the next session, and the watcher, no longer see it.
    assert [r.text for r in reminders.pending(settings.reminders_path)] == ["later"]


def test_reminders_that_come_due_during_a_turn_show_after_it(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    agent, client = make_agent(settings, tmp_path, ui)
    lines = iter(["hello", "/exit"])

    def type_line(prompt: str = "") -> str:
        line = next(lines)
        if line == "hello":
            _set(settings, "tea is ready", 0)
        return line

    monkeypatch.setattr("builtins.input", type_line)
    assert cli.repl(agent, client, ui) == 0
    text = output(ui)
    assert text.index("Hello from the NPU") < text.index("Reminder: tea is ready")


def test_the_terminal_shows_where_a_reminder_will_show(ui: cli.TerminalUI) -> None:
    # Folded into "(+1 lines)", only the model's reply could tell it (#397).
    from hearth.tools import WHERE_IT_SHOWS

    ui.tool_end("remind", f"Reminder 1 set for noon: tea\n{WHERE_IT_SHOWS}", True)
    assert output(ui) == f"  ⎿ Reminder 1 set for noon: tea\n    {WHERE_IT_SHOWS}\n"


def test_one_prompt_says_where_a_reminder_shows_and_takes_none(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A script that runs hearth -p would use up the user's reminders (#397).
    from hearth import reminders
    from hearth.tools import WHERE_IT_SHOWS

    _set(settings, "call the dentist", -5)
    agents: list[Agent] = []

    def run(agent: Agent, text: str, images: Any = None) -> str:
        agents.append(agent)
        tool = agent.tools["remind"]
        return tool.run({"when": "in 20 minutes", "text": "tea"}, agent.ctx)

    replies: list[str | None] = []
    run_turn = cli.run_turn

    def keep(*args: Any, **fields: Any) -> str | None:
        replies.append(run_turn(*args, **fields))
        return replies[-1]

    monkeypatch.setattr(Agent, "run", run)
    monkeypatch.setattr(cli, "run_turn", keep)
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=fake_lemonade()),
    )
    lines = iter(["remind me", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    left = reminders.pending(settings.reminders_path)
    assert cli.main(["-p", "remind me", "--cwd", str(tmp_path)]) == 0
    assert replies[0] is not None and replies[0].endswith(f": tea\n{WHERE_IT_SHOWS}")
    assert reminders.pending(settings.reminders_path)[0] == left[0]
    # A chat in the terminal shows them itself, so it takes that one.
    assert cli.main(["--cwd", str(tmp_path)]) == 0
    assert replies[1] is not None and replies[1].endswith(": tea")
    texts = [r.text for r in reminders.pending(settings.reminders_path)]
    assert texts == ["tea", "tea"] and len(agents) == 2


def test_reminders_command(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)

    def run(line: str) -> str:
        start = len(output(ui))
        assert cli.handle_command(line, agent, client, ui)
        return output(ui)[start:]

    assert run("/reminders") == "No reminders are set.\n"
    _set(settings, "stretch", 30)
    listed = run("/reminders")
    # With the year when half an hour from now is in the next one.
    assert re.search(
        r"1\. \w{3} \d+ \w{3}(?: \d{4})?, \d\d:\d\d \(in 30 minutes\): stretch",
        listed,
    )
    assert "/reminders cancel N" in listed
    assert "There is no reminder 7" in run("/reminders cancel 7")
    assert run("/reminders cancel 1") == "Cancelled reminder 1: stretch\n"
    wrong = run("/reminders delete")
    assert "/reminders cancel N" in wrong
    for number in NOT_NUMBERS:
        assert run(f"/reminders cancel {number}") == wrong
    assert "/reminders" in cli.HELP


def test_hearth_reminders_lists_them_without_a_server(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    _set(settings, "water the plants", 90)
    assert cli.main(["reminders"]) == 0
    assert "water the plants" in capsys.readouterr().out
    settings.reminders_path.write_text("{", encoding="utf-8")
    assert cli.main(["reminders"]) == 1


def test_watch_shows_due_reminders_as_notifications(
    settings: Settings, ui: cli.TerminalUI
) -> None:
    from hearth import reminders

    _set(settings, "missed while off", -60)
    _set(settings, "stand up", 0)
    _set(settings, "later", 10)
    shown: list[str] = []
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        # The watcher is seen as running while it sleeps.
        assert reminders.watcher_running(settings.home, reminders.now())
        assert cli.watcher_status(settings) == "Reminder watcher: running"
        waits.append(seconds)

    def show(text: str) -> str | None:
        shown.append(text)
        return "notify-send failed: no D-Bus session" if "stand" in text else None

    assert cli.watch_reminders(settings, ui, show=show, sleep=sleep, rounds=2) == 0
    # The one it could not show is not tried again and again.
    assert len(shown) == 2
    assert shown[0].startswith("missed while off (due ") and shown[1] == "stand up"
    assert "Could not show a notification: notify-send failed" in output(ui)
    assert "The next session will show this reminder" in output(ui)
    # It sleeps until the next one is due, but no longer than it takes to see
    # a reminder a session has added since.
    assert waits == [reminders.WATCH_SLEEP] * 2
    left = reminders.pending(settings.reminders_path)
    assert [(r.text, r.unshown) for r in left] == [("stand up", True), ("later", False)]
    # Not lost: the next session shows it.
    cli.show_due(settings.reminders_path, ui)
    assert "Reminder: stand up" in output(ui)
    assert [r.text for r in reminders.pending(settings.reminders_path)] == ["later"]
    # Stopped, it says so.
    assert not reminders.watcher_running(settings.home, reminders.now())


def test_watch_sleeps_only_until_the_next_reminder(
    settings: Settings, ui: cli.TerminalUI
) -> None:
    _set(settings, "soon", 0.1)
    waits: list[float] = []
    cli.watch_reminders(settings, ui, show=lambda t: None, sleep=waits.append, rounds=1)
    assert 0.5 <= waits[0] <= 6.5


def test_watch_goes_on_after_a_bad_file(settings: Settings, ui: cli.TerminalUI) -> None:
    settings.home.mkdir(parents=True, exist_ok=True)
    settings.reminders_path.write_text("{", encoding="utf-8")
    waits: list[float] = []
    cli.watch_reminders(settings, ui, show=lambda t: None, sleep=waits.append, rounds=2)
    assert len(waits) == 2 and "is not valid JSON" in output(ui)


def test_all_that_reads_reminders_in_another_encoding_says_so(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    # As Windows PowerShell's Set-Content writes an accented letter (#394).
    settings.home.mkdir(parents=True, exist_ok=True)
    path = settings.reminders_path
    path.write_bytes('{"reminders": [{"text": "café"}]}'.encode("cp1252"))
    problem = f"{path} is not saved as UTF-8"

    def said(read: Callable[[cli.TerminalUI], object]) -> str:
        ui = cli.TerminalUI(out=io.StringIO(), color=False)
        read(ui)
        return output(ui)

    assert problem in said(lambda ui: cli.show_due(path, ui))
    assert problem in said(lambda ui: cli.reminders_command("", path, ui))
    assert problem in said(lambda ui: cli.reminders_command("cancel 1", path, ui))
    # With nothing else wrong, this is what makes --doctor fail.
    codes: list[int] = []
    healthy = fake_lemonade(npu=True)
    doctor = said(lambda ui: codes.append(cli.doctor(settings, ui, healthy)))
    assert problem in doctor
    assert codes == [1]
    assert problem in said(
        lambda ui: cli.watch_reminders(
            settings, ui, show=lambda t: None, sleep=lambda s: None, rounds=1
        )
    )
    assert cli.main(["reminders"]) == 1
    assert problem in capsys.readouterr().out


def test_doctor_says_whether_the_watcher_runs(
    settings: Settings, ui: cli.TerminalUI
) -> None:
    _set(settings, "x", 30)
    assert cli.doctor(settings, ui, down()) == 1
    assert (
        "Reminder watcher: not running, so reminders show only in a chat (1 set): in "
        "the terminal, or with hearth-agent in VS Code."
        in (" ".join(output(ui).split()))
    )


def test_watch_does_not_start_without_a_way_to_notify(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from hearth import notify

    monkeypatch.setattr(notify, "command", lambda *a, **k: None)
    monkeypatch.setattr(notify, "system", lambda: "linux")
    _set(settings, "due", -1)
    assert cli.main(["reminders", "--watch"]) == 1
    err = " ".join(capsys.readouterr().out.split())
    assert "no way to show a desktop notification on linux (install notify-send" in err
    # Left in the file, for a session to show.
    assert len(cli.reminders.pending(settings.reminders_path)) == 1


def test_watch_gives_back_what_it_could_not_show_when_stopped(
    settings: Settings, ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hearth import reminders

    for text in ("first", "second", "third"):
        _set(settings, text, -1)
    shown: list[str] = []

    def show(text: str) -> str | None:
        if text == "second":
            raise KeyboardInterrupt  # Ctrl-C while a notification is sent
        shown.append(text)
        return None

    assert cli.watch_reminders(settings, ui, show=show, sleep=lambda s: None) == 0
    assert shown == ["first"]
    left = reminders.pending(settings.reminders_path)
    assert [(r.text, r.unshown) for r in left] == [("second", True), ("third", True)]


def _set_repeat(settings: Settings, text: str) -> None:
    """A repeat due every day, whose last time was within the last minute."""
    from hearth import reminders

    at = reminders.now().replace(second=0, microsecond=0)
    repeat = reminders.Repeat(frozenset(range(7)), at.hour, at.minute)
    reminders.add(settings.reminders_path, text, at, "", at, repeat)


def test_watch_shows_a_repeat_and_sets_the_next(
    settings: Settings, ui: cli.TerminalUI
) -> None:
    from datetime import timedelta

    from hearth import reminders

    _set_repeat(settings, "standup")
    shown: list[str] = []
    waits: list[float] = []

    def show(text: str) -> str | None:
        shown.append(text)
        return None

    cli.watch_reminders(settings, ui, show=show, sleep=waits.append, rounds=3)
    assert shown == ["standup"] and waits == [reminders.WATCH_SLEEP] * 3
    cli.show_due(settings.reminders_path, ui)
    assert "Reminder: standup" not in output(ui)
    [left] = reminders.pending(settings.reminders_path)
    assert timedelta(hours=22) < left.due - reminders.now() < timedelta(hours=26)
    cli.reminders_command("", settings.reminders_path, ui)
    assert ", every day at " in output(ui)
    cli.reminders_command("cancel 1", settings.reminders_path, ui)
    assert "Cancelled reminder 1, every day at " in output(ui)
    assert reminders.pending(settings.reminders_path) == []


def test_a_repeat_the_watcher_could_not_show_is_shown_once_by_a_session(
    settings: Settings, ui: cli.TerminalUI
) -> None:
    from hearth import reminders

    _set_repeat(settings, "standup")
    tried: list[str] = []
    waits: list[float] = []

    def show(text: str) -> str | None:
        tried.append(text)
        return "no D-Bus session"

    cli.watch_reminders(settings, ui, show=show, sleep=waits.append, rounds=3)
    # Neither tried again at once, nor does the watcher wake for it.
    assert tried == ["standup"] and waits == [reminders.WATCH_SLEEP] * 3
    cli.show_due(settings.reminders_path, ui)
    cli.show_due(settings.reminders_path, ui)
    assert output(ui).count("Reminder: standup") == 1
    [left] = reminders.pending(settings.reminders_path)
    assert left.due > reminders.now() and not left.unshown


def test_a_repeat_that_cannot_go_back_is_not_called_lost(
    settings: Settings, ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hearth import reminders

    def fails(path: Path, reminder: reminders.Reminder) -> None:
        raise reminders.ReminderFileError("disk full")

    _set_repeat(settings, "standup")
    taken = reminders.take_due(settings.reminders_path, reminders.now())
    monkeypatch.setattr(reminders, "give_back", fails)
    cli.deliver(settings.reminders_path, taken, reminders.now(),
                lambda t: "no notify-send", ui)  # fmt: skip
    assert "Reminder 1 (standup) was not shown this time: disk full" in output(ui)
    assert len(reminders.pending(settings.reminders_path)) == 1


def test_one_reminder_that_cannot_go_back_does_not_keep_out_the_rest(
    settings: Settings, ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hearth import reminders

    for text in ("first", "second"):
        _set(settings, text, -1)
    taken = reminders.take_due(settings.reminders_path, reminders.now())
    give_back = reminders.give_back

    def fails_once(path: Path, reminder: reminders.Reminder) -> None:
        if reminder.text == "first":
            raise reminders.ReminderFileError("disk full")
        give_back(path, reminder)

    monkeypatch.setattr(reminders, "give_back", fails_once)
    cli.deliver(settings.reminders_path, taken, reminders.now(),
                lambda t: "no notify-send", ui)  # fmt: skip
    assert "Reminder 1 (first) is lost: disk full" in output(ui)
    assert [r.text for r in reminders.pending(settings.reminders_path)] == ["second"]
