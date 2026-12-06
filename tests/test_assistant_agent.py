"""Tests for the agent loop, system prompt and settings."""

from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import pytest

from hearth.agent import (
    DROPPED_OUTPUT,
    KEEP_RECENT_TOOL_RESULTS,
    LOOP_NOTE,
    LOOP_NUDGE,
    MAX_NUDGES,
    NUDGE,
    REPEATED_FAILURE,
    Agent,
    AgentUI,
    announces_step,
    context_length,
    estimate_tokens,
    is_turn_start,
)
from hearth.config import (
    Settings,
    candidate_base_urls,
    normalize_base_url,
    windows_host_ip,
)
from hearth.llm import REPETITION, Completion, LemonadeError, ToolCall
from hearth.permissions import PermissionPolicy
from hearth.prompt import build_system_prompt, read_limited
from hearth.tools import Tool, ToolContext


class FakeModel:
    """Replays scripted completions and records what it was sent."""

    def __init__(self, *replies: Completion | BaseException) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict[str, Any]]] = []

    def chat(self, messages, *, model, tools=None, on_text=None, **kwargs):
        self.requests.append([dict(m) for m in messages])
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if on_text and reply.content:
            on_text(reply.content)
        return reply


class RecordingUI(AgentUI):
    def __init__(self) -> None:
        self.events: list[tuple] = []

    def text(self, chunk: str) -> None:
        self.events.append(("text", chunk))

    def tool_start(self, tool: str, summary: str) -> None:
        self.events.append(("start", tool, summary))

    def tool_end(self, tool: str, result: str, ok: bool) -> None:
        self.events.append(("end", tool, ok))

    def tool_failed(self, call: ToolCall, kind: str, error: str) -> None:
        self.events.append(("failed", call.name, kind))


def call(name: str, call_id: str = "c1", **arguments: Any) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(home=tmp_path / "home", max_steps=5)


def make_agent(
    model: FakeModel, settings: Settings, cwd: Path, mode: str = "auto"
) -> Agent:
    return Agent(
        client=model,
        settings=settings,
        policy=PermissionPolicy(mode),
        cwd=cwd,
        ui=RecordingUI(),
    )


def test_plain_reply(settings: Settings, tmp_path: Path) -> None:
    model = FakeModel(Completion("Hi there", usage={"completion_tokens": 3}))
    agent = make_agent(model, settings, tmp_path)

    assert agent.run("hello") == "Hi there"
    assert agent.messages == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
    assert model.requests[0][0]["role"] == "system"
    assert agent.last_stats.completion_tokens == 3


def test_tool_loop_runs_tools_and_feeds_results_back(
    settings: Settings, tmp_path: Path
) -> None:
    (tmp_path / "notes.txt").write_text("buy milk\n")
    model = FakeModel(
        Completion("", tool_calls=[call("read_file", path="notes.txt")]),
        Completion("Your note says to buy milk."),
    )
    agent = make_agent(model, settings, tmp_path)

    reply = agent.run("what's in notes.txt?")

    assert reply == "Your note says to buy milk."
    tool_message = agent.messages[2]
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "c1"
    assert "buy milk" in tool_message["content"]
    assert agent.messages[1]["tool_calls"][0]["function"]["name"] == "read_file"
    assert ("start", "read_file", "notes.txt") in agent.ui.events
    assert agent.last_stats.tool_calls == 1 and agent.last_stats.steps == 2


@pytest.mark.parametrize(
    ("bad_call", "expected", "kind"),
    [
        (call("teleport"), "no tool named 'teleport'", "unknown-tool"),
        (call("read_function", path="a.py"), "Did you mean read_file?", "unknown-tool"),
        (ToolCall("c1", "glob", {}, parse_error="not JSON"), "valid JSON", "bad-json"),
        (call("read_file"), "missing required argument", "bad-args"),
        (call("read_file", path="nope.txt"), "no such file", "tool-error"),
        (call("bash", command="rm -rf /"), "Blocked", "denied"),
    ],
)
def test_tool_problems_are_reported_to_the_model(
    bad_call: ToolCall, expected: str, kind: str, settings: Settings, tmp_path: Path
) -> None:
    model = FakeModel(Completion("", tool_calls=[bad_call]), Completion("ok"))
    agent = make_agent(model, settings, tmp_path)

    agent.run("go")

    assert expected in agent.messages[2]["content"]
    ends = [e for e in agent.ui.events if e[0] in ("end", "failed")]
    assert ends == [("end", bad_call.name, False), ("failed", bad_call.name, kind)]


def test_repeating_a_failed_call_is_pointed_out(
    settings: Settings, tmp_path: Path
) -> None:
    model = FakeModel(
        Completion("", tool_calls=[call("read_file", "a", path="nope.txt")]),
        Completion("", tool_calls=[call("read_file", "b", path="nope.txt")]),
        Completion("", tool_calls=[call("read_file", "c", path="other.txt")]),
        Completion("I can't find it."),
    )
    agent = make_agent(model, settings, tmp_path)
    agent.run("read nope.txt")
    results = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert [REPEATED_FAILURE in r for r in results] == [False, True, False]

    # A new turn starts afresh.
    model.replies = [
        Completion("", tool_calls=[call("read_file", "d", path="nope.txt")]),
        Completion("Still missing."),
    ]
    agent.run("try again")
    assert REPEATED_FAILURE not in agent.messages[-2]["content"]


def test_unexpected_os_error_is_reported(settings: Settings, tmp_path: Path) -> None:
    (tmp_path / "dir.txt").mkdir()
    model = FakeModel(
        Completion("", tool_calls=[call("write_file", path="dir.txt", content="x")]),
        Completion("ok"),
    )
    agent = make_agent(model, settings, tmp_path)
    agent.run("go")
    assert agent.messages[2]["content"].startswith("Error: IsADirectoryError")
    assert ("failed", "write_file", "crash") in agent.ui.events


def test_readonly_mode_refuses_writes(settings: Settings, tmp_path: Path) -> None:
    model = FakeModel(
        Completion("", tool_calls=[call("write_file", path="x", content="y")]),
        Completion("I can't write in read-only mode."),
    )
    agent = make_agent(model, settings, tmp_path, mode="readonly")
    agent.run("write x")
    assert "read-only" in agent.messages[2]["content"]
    assert not (tmp_path / "x").exists()


def test_stops_after_max_steps(settings: Settings, tmp_path: Path) -> None:
    settings.max_steps = 2
    looping = [
        Completion("", tool_calls=[call("glob", f"c{i}", pattern="*")])
        for i in range(2)
    ]
    agent = make_agent(FakeModel(*looping), settings, tmp_path)
    assert "Stopped after 2 steps" in agent.run("loop forever")
    assert agent.last_stats.hit_step_limit


def test_interrupt_leaves_a_valid_history(settings: Settings, tmp_path: Path) -> None:
    class InterruptingUI(RecordingUI):
        def tool_start(self, tool: str, summary: str) -> None:
            raise KeyboardInterrupt

    model = FakeModel(
        Completion(
            "",
            tool_calls=[call("glob", "a", pattern="*"), call("glob", "b", pattern="*")],
        )
    )
    agent = make_agent(model, settings, tmp_path)
    agent.ui = InterruptingUI()

    with pytest.raises(KeyboardInterrupt):
        agent.run("go")

    results = [m for m in agent.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == ["a", "b"]
    assert all(m["content"] == "Interrupted by the user." for m in results)


def test_lemonade_error_propagates_and_history_survives(
    settings: Settings, tmp_path: Path
) -> None:
    model = FakeModel(LemonadeError("down"), Completion("back"))
    agent = make_agent(model, settings, tmp_path)
    with pytest.raises(LemonadeError):
        agent.run("first")
    assert agent.run("second") == "back"


def test_reset_clears_history_and_todos(settings: Settings, tmp_path: Path) -> None:
    agent = make_agent(FakeModel(Completion("x")), settings, tmp_path)
    agent.run("hi")
    agent.ctx.todos.append({"content": "a", "status": "pending"})
    agent.reset()
    assert agent.messages == [] and agent.ctx.todos == []


def test_context_trimming(settings: Settings, tmp_path: Path) -> None:
    settings.max_tokens = 100
    agent = make_agent(FakeModel(), settings, tmp_path)
    agent.context_tokens = 2048 + 100 + 300  # budget: 300 tokens (~1050 chars)
    big = "x" * 700
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": big},
        {"role": "assistant", "content": "done 1"},
        {"role": "user", "content": "turn 2"},
        {"role": "tool", "tool_call_id": "2", "content": big},
    ]

    trimmed = agent._fit_context(messages)

    assert trimmed[3]["content"] == DROPPED_OUTPUT
    assert trimmed[-1]["content"] == big  # the current turn is never touched
    assert messages[3]["content"] == big  # the stored history is not changed

    agent.context_tokens = 2048 + 100 + 220
    trimmed = agent._fit_context(messages)
    assert [m["content"] for m in trimmed[:2]] == ["sys", "turn 2"]


def test_trimming_keeps_the_request_that_a_nudge_follows(
    settings: Settings, tmp_path: Path
) -> None:
    settings.max_tokens = 100
    agent = make_agent(FakeModel(), settings, tmp_path)
    agent.context_tokens = 2048 + 100 + 260  # just over: something must give
    big = "x" * 700
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "the real request"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": big},
        {"role": "assistant", "content": "Let me check the config."},
        {"role": "user", "content": NUDGE},
    ]

    trimmed = agent._fit_context(messages)

    assert trimmed[1]["content"] == "the real request"
    assert trimmed[3]["content"] == big  # newest result of the current turn


def test_trimming_blanks_old_output_inside_one_long_turn(
    settings: Settings, tmp_path: Path
) -> None:
    settings.max_tokens = 100
    agent = make_agent(FakeModel(), settings, tmp_path)
    agent.context_tokens = 2048 + 100 + 600  # room for about three results
    big = "x" * 700
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "a long task"},
    ]
    for n in range(5):
        messages.append({"role": "tool", "tool_call_id": str(n), "content": big})

    trimmed = agent._fit_context(messages)

    results = [m["content"] for m in trimmed if m["role"] == "tool"]
    assert results[-KEEP_RECENT_TOOL_RESULTS:] == [big] * KEEP_RECENT_TOOL_RESULTS
    assert results[0] == DROPPED_OUTPUT
    assert trimmed[1]["content"] == "a long task"
    assert estimate_tokens(trimmed) <= 600


def test_unexpected_tool_failure_becomes_a_result(
    settings: Settings, tmp_path: Path
) -> None:
    class Broken(Tool):
        name = "broken"
        description = "always fails"
        parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

        def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
            raise RuntimeError("bug in the tool")

    model = FakeModel(
        Completion("", tool_calls=[call("broken")]), Completion("It failed.")
    )
    agent = make_agent(model, settings, tmp_path)
    agent.tools = {"broken": Broken()}

    assert agent.run("try it") == "It failed."
    tool_results = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert tool_results == ["Error: RuntimeError: bug in the tool"]


def test_context_length_reads_model_info() -> None:
    class Info:
        def __init__(self, value: Any) -> None:
            self.value = value

        def model_info(self, model: str) -> dict:
            if isinstance(self.value, Exception):
                raise self.value
            return self.value

    assert context_length(Info({"context_length": 4096}), "m") == 4096
    assert context_length(Info({"max_context_window": 8192}), "m") == 8192
    assert context_length(Info({}), "m") == 32768
    assert context_length(Info(LemonadeError("x")), "m", default=7) == 7


# -- system prompt ---------------------------------------------------------------


def test_system_prompt_includes_project_and_memory(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("Always use uv.")
    memory = tmp_path / "memory.md"
    memory.write_text("- Name is Sam\n")

    prompt = build_system_prompt(tmp_path, memory, "M-NPU", datetime(2026, 1, 2, 3, 4))

    assert "You are Hearth" in prompt
    assert f"Working directory: {tmp_path}" in prompt
    assert "Friday, January 02, 2026 03:04" in prompt
    assert "Model: M-NPU" in prompt
    assert "Project instructions from AGENTS.md:\nAlways use uv." in prompt
    assert "- Name is Sam" in prompt


def test_hearth_md_takes_priority(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("agents")
    (tmp_path / "HEARTH.md").write_text("hearth")
    prompt = build_system_prompt(tmp_path, tmp_path / "none", "m")
    assert "from HEARTH.md:\nhearth" in prompt
    assert "agents" not in prompt


def test_read_limited(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_text("abcdefghij")
    assert read_limited(path, 100) == "abcdefghij"
    assert read_limited(path, 4).startswith("abcd\n[... truncated]")
    assert read_limited(path, 4, keep_end=True).endswith("ghij")
    assert read_limited(tmp_path / "missing", 4) == ""


# -- settings --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("localhost:13305", "http://localhost:13305/v1"),
        ("http://host:1/", "http://host:1/v1"),
        ("http://host:1/v1", "http://host:1/v1"),
        ("http://host:1/api/v1", "http://host:1/api/v1"),
    ],
)
def test_normalize_base_url(given: str, expected: str) -> None:
    assert normalize_base_url(given) == expected


def test_settings_from_env(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "LEMONADE_BASE_URL": "10.0.0.2:13305",
            "HEARTH_MODEL": "Phi-4-NPU",
            "HEARTH_PERMISSION_MODE": "readonly",
            "HEARTH_HOME": str(tmp_path),
            "HEARTH_MAX_TOKENS": "512",
            "HEARTH_TEMPERATURE": "0.2",
            "HEARTH_DEBUG_LOG": str(tmp_path / "debug.log"),
        }
    )
    assert settings.base_url == "http://10.0.0.2:13305/v1"
    assert settings.model == "Phi-4-NPU"
    assert settings.permission_mode == "readonly"
    assert settings.memory_path == tmp_path / "memory.md"
    assert settings.history_path == tmp_path / "history"
    assert settings.max_tokens == 512
    assert settings.temperature == 0.2
    assert settings.debug_log == tmp_path / "debug.log"
    assert Settings.from_env({}).base_url is None
    with pytest.raises(ValueError):
        Settings.from_env({"HEARTH_PERMISSION_MODE": "yolo"})


def test_windows_host_ip_reads_default_route(tmp_path: Path) -> None:
    route = tmp_path / "route"
    route.write_text(
        "Iface\tDestination\tGateway\tFlags\n"
        "eth0\t0010A8C0\t00000000\t0001\n"
        "eth0\t00000000\t011013AC\t0003\n"
    )
    assert windows_host_ip(route) == "172.19.16.1"
    assert windows_host_ip(tmp_path / "missing") is None
    assert candidate_base_urls(1)[0] == "http://localhost:1/v1"


# -- nudging -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "announces"),
    [
        ("I'll retrieve the file content to analyze it..", True),
        ("Found it. Let me view the content of `calc.py`.", True),
        ("The test failed. Now I need to inspect calc.py", True),
        ("I fixed the bug in calc.py. The test now passes.", False),
        ("Done. Let me know if you need anything else.", False),
        ("Understood. I'll use uv from now on. Let me know what's next!", False),
        ("Should I also update the README? I'll wait for you.", False),
        ("Shall I go ahead and delete it?", False),
        # Filler after the promise, as Qwen3-4B on the NPU produced it.
        (
            "I'll list the files in the `tests` directory to determine the "
            "number of test files. \n\nProceeding with the next step.",
            True,
        ),
        ("Found the tests directory. Moving on to counting the files.", True),
        ("Let me look closer. One moment.", True),
        ("There are 6 test files. Proceeding was not needed.", False),
        ("Fixed. The next step is up to you: restart the server.", False),
        ("", False),
        # Final replies from Qwen3.5-4B-NPU benchmark runs that stopped early.
        ("Found the port configuration!", True),
        ("Need to rename the function definition itself in users.py", True),
        (
            "I will examine it for the port.\n\nReading the content of `settings.toml`.",
            True,
        ),
        (
            "I will now perform the replacement.\n\nReplacing `fetch_user` in api.py...",
            True,
        ),
        # ...and real final answers that must stay final.
        (
            "Found it - the server listens on port 8417 according to settings.toml.",
            False,
        ),
        ("You need to restart the server for this to take effect.", False),
        ("Both tests pass now. The bug was that `add()` returned `a - b`.", False),
        (
            "Looking at the code, I can count the lines:\n\n- `clamp`: 3 lines\n"
            "- `normalize_address`: 21 lines\n\nThe longest is `normalize_address`."
            "\n\nnormalize_address",
            False,
        ),
    ],
)
def test_announces_step(text: str, announces: bool) -> None:
    assert announces_step(text) is announces


def test_announced_step_after_tool_use_gets_nudged(
    settings: Settings, tmp_path: Path
) -> None:
    model = FakeModel(
        Completion("", tool_calls=[call("glob", pattern="*")]),
        Completion("Let me read the file next."),
        Completion("All done: nothing to fix."),
    )
    agent = make_agent(model, settings, tmp_path)

    assert agent.run("check things") == "All done: nothing to fix."
    assert agent.last_stats.nudges == 1
    assert {"role": "user", "content": NUDGE} in agent.messages


def test_a_looping_reply_gets_a_nudge_then_a_note(
    settings: Settings, tmp_path: Path
) -> None:
    looped = Completion("Now I need to update jobs.py.", finish_reason=REPETITION)
    model = FakeModel(looped, Completion("Updated jobs.py."))
    agent = make_agent(model, settings, tmp_path)
    assert agent.run("rename it") == "Updated jobs.py."
    assert {"role": "user", "content": LOOP_NUDGE} in agent.messages
    assert not is_turn_start(agent.messages[-2])

    stuck = FakeModel(looped, looped, looped)
    reply = make_agent(stuck, settings, tmp_path).run("rename it")
    assert reply == f"Now I need to update jobs.py.\n\n{LOOP_NOTE}"


def test_nudges_are_capped_and_skipped_without_tool_use(
    settings: Settings, tmp_path: Path
) -> None:
    chatty = FakeModel(Completion("Let me think about that."))
    assert make_agent(chatty, settings, tmp_path).run("hi") == (
        "Let me think about that."
    )

    stubborn = FakeModel(
        Completion("", tool_calls=[call("glob", pattern="*")]),
        *[Completion("Let me check again.") for _ in range(MAX_NUDGES + 1)],
    )
    agent = make_agent(stubborn, settings, tmp_path)
    assert agent.run("go") == "Let me check again."
    assert agent.last_stats.nudges == MAX_NUDGES
