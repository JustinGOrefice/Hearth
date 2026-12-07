"""Tests for the terminal interface."""

import io
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from hearth import cli
from hearth.agent import Agent
from hearth.config import Settings
from hearth.llm import LemonadeClient, LemonadeError
from hearth.permissions import PermissionPolicy
from hearth.tools import BashTool, WriteFileTool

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


def fake_lemonade(reply: str = "Hello from the NPU") -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/health"):
            return httpx.Response(200, json={"status": "ok", "version": "2026.49.0"})
        if path.endswith("/models"):
            return httpx.Response(200, json=MODELS)
        if "/models/" in path:
            return httpx.Response(200, json={"context_length": 32768})
        if path.endswith("/chat/completions"):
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


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    for name in ["HEARTH_BASE_URL", "LEMONADE_BASE_URL", "HEARTH_MODEL"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path / "home"))
    return Settings(base_url="http://lemonade.test/v1", home=tmp_path / "home")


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
        cli, "candidate_base_urls", lambda: ["http://other/v1", "http://lemonade/v1"]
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
    monkeypatch.setattr(cli, "candidate_base_urls", lambda: ["http://a/v1"])
    monkeypatch.setattr(cli, "is_wsl", lambda: True)
    with pytest.raises(LemonadeError, match="networkingMode=mirrored"):
        cli.connect(settings, down())


def test_doctor(settings: Settings, ui: cli.TerminalUI) -> None:
    assert cli.doctor(settings, ui, fake_lemonade()) == 0
    assert "Lemonade 2026.49.0" in output(ui)
    assert "2 for the NPU" in output(ui)

    settings.model = "Missing-NPU"
    assert cli.doctor(settings, ui, fake_lemonade()) == 1
    assert "lemonade pull Missing-NPU" in output(ui)
    assert cli.doctor(settings, ui, down()) == 1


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
    assert run("/model") and "Current model: Phi-4-NPU" in output(ui)
    assert run("/mode readonly") and agent.policy.mode == "readonly"
    assert run("/mode yolo") and "Unknown permission mode" in output(ui)
    assert run("/todos") and "(no todos)" in output(ui)
    assert run("/memory") and "Nothing remembered yet" in output(ui)
    settings.memory_path.parent.mkdir(parents=True)
    settings.memory_path.write_text("- likes tea\n")
    assert run("/memory") and "likes tea" in output(ui)
    assert run("/reset") and "new conversation" in output(ui)
    assert run("/bogus") and "Unknown command /bogus" in output(ui)
    assert not run("/exit")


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
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=fake_lemonade()),
    )
    assert cli.main(["-p", "hi", "--cwd", str(tmp_path)]) == 0
    assert "Hello from the NPU" in capsys.readouterr().out


def test_main_reports_connection_failure(
    monkeypatch: pytest.MonkeyPatch, capsys, settings: Settings
) -> None:
    def fail(_: Any) -> LemonadeClient:
        raise LemonadeError("Could not reach Lemonade Server.")

    monkeypatch.setattr(cli, "connect", fail)
    assert cli.main(["-p", "hi"]) == 1
    assert "Could not reach" in capsys.readouterr().out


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
    agent.context_tokens = 32768
    assert cli.small_window_note(agent) is None


def test_repl_exits_on_eof(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    agent, client = make_agent(settings, tmp_path, ui)

    def eof(prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert cli.repl(agent, client, ui) == 0


def test_run_turn_handles_interrupt_and_errors(ui: cli.TerminalUI) -> None:
    class Raises:
        def __init__(self, exc: BaseException) -> None:
            self.exc = exc

        def run(self, text: str) -> str:
            raise self.exc

    assert cli.run_turn(Raises(KeyboardInterrupt()), "x", ui) is None
    assert cli.run_turn(Raises(LemonadeError("boom")), "x", ui) is None
    assert "(stopped)" in output(ui) and "boom" in output(ui)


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


def test_confirm_prompt(ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    assert ui.confirm(BashTool(), {"command": "make test"}) == "y"
    assert "make test" in output(ui)
    assert ui.confirm(WriteFileTool(), {"path": "a", "content": "z" * 300}) == "y"
    assert '"path": "a"' in output(ui) and "..." in output(ui)

    def eof(prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert ui.confirm(BashTool(), {"command": "x"}) == "n"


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
