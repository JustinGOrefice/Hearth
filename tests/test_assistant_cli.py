"""Tests for the terminal interface."""

import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hearth import cli
from hearth.agent import LOOP_NOTE, Agent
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


def fake_lemonade(
    reply: str = "Hello from the NPU", delta: dict[str, Any] | None = None
) -> httpx.MockTransport:
    """Lemonade answering every chat with one chunk: reply, or the delta given."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/health"):
            return httpx.Response(200, json={"status": "ok", "version": "2026.49.0"})
        if path.endswith("/models"):
            return httpx.Response(200, json=MODELS)
        if "/models/" in path:
            return httpx.Response(200, json={"context_length": 32768})
        if path.endswith("/chat/completions"):
            chunk = {"choices": [{"index": 0, "delta": delta or {"content": reply}}]}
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


def make_agent(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    transport: httpx.MockTransport | None = None,
):
    client = LemonadeClient(
        settings.base_url or "", transport=transport or fake_lemonade()
    )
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


def test_repl_says_when_the_agent_stops_at_the_step_limit(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The agent writes this note itself, so it never streams from the model.
    call = {"function": {"name": "glob", "arguments": '{"pattern": "*"}'}}
    lemonade = fake_lemonade(delta={"tool_calls": [{"index": 0, **call}]})
    settings.max_steps = 2
    agent, client = make_agent(settings, tmp_path, ui, lemonade)
    lines = iter(["tidy up", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert cli.repl(agent, client, ui) == 0
    note = "(Stopped after 2 steps. Say 'continue' to let me keep going.)"
    assert output(ui).count("● glob") == 2
    assert output(ui).count(note) == 1
    assert output(ui).endswith(note + "\n")


# Without </think> the default model's whole reply streams as thinking.
@pytest.mark.parametrize("start", ["</think>", ""])
def test_one_shot_says_when_a_looping_reply_was_cut_off(
    start: str,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    lemonade = fake_lemonade(start + "All done. " + "and again " * 100)
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=lemonade),
    )
    assert cli.main(["-p", "hi", "--cwd", str(tmp_path)]) == 0
    shown = capsys.readouterr().out
    assert shown.count(LOOP_NOTE) == 1
    assert shown.endswith(LOOP_NOTE + "\n")


def test_a_reply_that_never_closes_its_thinking_is_shown_once_as_thinking(
    settings: Settings, tmp_path: Path
) -> None:
    ui = cli.TerminalUI(out=io.StringIO(), color=True)
    agent, _ = make_agent(settings, tmp_path, ui)
    assert agent.settings.model == "Qwen3.5-4B-NPU"  # its replies open with thinking
    assert cli.run_turn(agent, "hi", ui) == "Hello from the NPU"
    assert output(ui) == ui.style.dim("Hello from the NPU") + "\n"


def test_terminal_ui_rendering(ui: cli.TerminalUI) -> None:
    ui.reasoning("hmm")
    ui.text("\n\nAnswer")
    ui.end_message()
    ui.tool_start("bash", "ls   -la " + "x" * 200)
    ui.tool_end("bash", "one\ntwo\nthree", ok=True)
    ui.tool_end("bash", "Error: nope", ok=False)
    text = output(ui)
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
