"""Tests for the Ollama backend, using streams shaped like Ollama 0.40's output."""

import io
import json
import re
import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from hearth import cli
from hearth.agent import (
    ABORTED_LOOP_NUDGE,
    CUT_OFF_ADVICE,
    CUT_OFF_ANSWER_NOTE,
    CUT_OFF_CALLS_BEFORE_STOP,
    CUT_OFF_NOTE,
    CUT_OFF_NUDGE,
    EMPTY_NUDGE,
    LONGER_REPLY_MARGIN,
    LOOP_NOTE,
    LOOPED_CALL_ADVICE,
    MAX_NUDGES,
    OLLAMA_LONGER_REPLY,
    REPEATED_FAILURE,
    STOPPED_CALL_NOTE,
    STOPPED_CALL_NUDGE,
    TOO_SLOW_NOTE,
    UNCOUNTED_PROMPT,
    Agent,
    AgentUI,
    context_window,
    estimate_tokens,
    is_turn_start,
    read_apart,
    read_schema_tokens,
    read_tokens,
    schema_tokens,
)
from hearth.bench.run import pick_models, warm_up
from hearth.config import Settings, parse_keep_alive
from hearth.llm import (
    CUT_OFF,
    LEAST_MEASURED,
    LOOPED_CALL,
    REPETITION,
    LemonadeClient,
    OllamaClient,
    ServerError,
    aborted_reply,
    ollama_format,
    ollama_messages,
    unparsed_call,
)
from hearth.permissions import PermissionPolicy
from hearth.serve import ProxyServer

from .test_assistant_cli import fake_lemonade

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]

TAGS = {
    "models": [
        {
            "name": "gpt-oss:20b",
            "details": {"parameter_size": "20.9B", "quantization_level": "MXFP4"},
            "capabilities": ["completion", "tools", "thinking"],
        },
        {
            "name": "llama3.2:latest",
            "details": {"parameter_size": "3.2B", "quantization_level": "Q4_K_M"},
            "capabilities": ["completion", "tools"],
        },
        {
            "name": "nomic-embed-text:latest",
            "details": {"parameter_size": "137M"},
            "capabilities": ["embedding"],
        },
    ]
}


def lines(*events: dict[str, Any]) -> bytes:
    return "".join(json.dumps(event) + "\n" for event in events).encode()


def message(done: bool = False, **fields: Any) -> dict[str, Any]:
    event: dict[str, Any] = {
        "model": "gpt-oss:20b",
        "message": {"role": "assistant", "content": "", **fields},
        "done": done,
    }
    return event


def end(reason: str = "stop", **fields: Any) -> dict[str, Any]:
    return {
        **message(True, **fields),
        "done_reason": reason,
        "prompt_eval_count": 168,
        "eval_count": 79,
    }


# As Ollama 0.40.19 streamed it for gpt-oss:20b: thinking a word at a time, then
# the whole call, with its arguments as an object, on the line that ends it.
TOOL_STREAM = lines(
    message(thinking="We"),
    message(thinking=" need to read README.md."),
    end(
        tool_calls=[
            {
                "id": "call_00zyfscm",
                "function": {
                    "index": 0,
                    "name": "read_file",
                    "arguments": {"path": "README.md"},
                },
            }
        ]
    ),
)


def fake_ollama(
    chat: bytes = lines(message(content="Hello from the GPU"), end()),
    *,
    requests: list[httpx.Request] | None = None,
    running: dict[str, int] | None = None,
    limit: int = 131072,
    memory: tuple[int, int] | None = None,
) -> httpx.MockTransport:
    """An Ollama that answers each chat with chat and keeps one model loaded.

    memory is the loaded model's size and the part of it in video memory, as
    /api/ps gives them.
    """
    running = {} if running is None else running

    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.19"})
        if path == "/api/tags":
            return httpx.Response(200, json=TAGS)
        if path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "capabilities": ["completion", "tools"],
                    "model_info": {
                        "gpt-oss.context_length": limit,
                        "gpt-oss.rope.scaling.original_context_length": 4096,
                    },
                },
            )
        if path == "/api/ps":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": name,
                            "model": name,
                            "context_length": size,
                            **(
                                {"size": memory[0], "size_vram": memory[1]}
                                if memory
                                else {}
                            ),
                        }
                        for name, size in running.items()
                    ]
                },
            )
        if path == "/api/generate":
            body = json.loads(request.content)
            if body.get("keep_alive") == 0:
                running.pop(body["model"], None)
            else:
                running.clear()
                running[body["model"]] = body.get("options", {}).get("num_ctx", 4096)
            return httpx.Response(200, json={"done": True, "done_reason": "load"})
        if path == "/api/chat":
            return httpx.Response(200, content=chat)
        return httpx.Response(404, text="404 page not found")

    return httpx.MockTransport(handler)


def client_for(transport: httpx.MockTransport, **kwargs: Any) -> OllamaClient:
    return OllamaClient("http://ollama.test:11434", transport=transport, **kwargs)


def sent(requests: list[httpx.Request], path: str) -> dict[str, Any]:
    return json.loads(next(r for r in requests if r.url.path == path).content)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:11434",
        "http://localhost:11434/",
        "http://localhost:11434/v1",
        "http://localhost:11434/api",
    ],
)
def test_base_url_is_the_server_root(url: str) -> None:
    assert OllamaClient(url).base_url == "http://localhost:11434"


def test_chat_sends_the_window_with_every_request() -> None:
    requests: list[httpx.Request] = []
    client = client_for(fake_ollama(requests=requests), num_ctx=20096)
    completion = client.chat(
        [{"role": "user", "content": "hi"}],
        model="gpt-oss:20b",
        max_tokens=512,
        temperature=0.0,
        options={"top_p": 0.9, "stop": ["\n\n"], "tool_choice": "auto"},
    )
    body = sent(requests, "/api/chat")
    assert body["options"] == {
        "num_ctx": 20096,
        "num_predict": 512,
        "temperature": 0.0,
        "top_p": 0.9,
        "stop": ["\n\n"],
    }
    assert body["stream"] is True
    assert "think" not in body and "tools" not in body
    assert "keep_alive" not in body  # Ollama's own default
    assert completion.content == "Hello from the GPU"
    assert completion.usage == {"prompt_tokens": 168, "completion_tokens": 79}
    assert completion.timing is not None


def test_one_stop_string_goes_as_a_list() -> None:
    requests: list[httpx.Request] = []
    client = client_for(fake_ollama(requests=requests))
    client.chat([{"role": "user", "content": "hi"}], model="gpt-oss:20b",
                options={"stop": "\n"})  # fmt: skip
    assert sent(requests, "/api/chat")["options"]["stop"] == ["\n"]


def test_thinking_off() -> None:
    requests: list[httpx.Request] = []
    client = client_for(fake_ollama(requests=requests))
    client.chat([{"role": "user", "content": "hi"}], model="qwen3:8b",
                options={"enable_thinking": False})  # fmt: skip
    # gpt-oss takes a level, not false.
    client.chat([{"role": "user", "content": "hi"}], model="gpt-oss:20b",
                options={"enable_thinking": False})  # fmt: skip
    chats = [json.loads(r.content) for r in requests if r.url.path == "/api/chat"]
    assert [c["think"] for c in chats] == [False, "low"]
    assert "enable_thinking" not in chats[0]["options"]


def test_tool_call_and_thinking() -> None:
    reasoning: list[str] = []
    requests: list[httpx.Request] = []
    client = client_for(fake_ollama(TOOL_STREAM, requests=requests))
    completion = client.chat(
        [{"role": "user", "content": "What is in README.md?"}],
        model="gpt-oss:20b",
        tools=TOOLS,
        on_reasoning=reasoning.append,
    )
    assert sent(requests, "/api/chat")["tools"] == TOOLS
    assert completion.reasoning == "We need to read README.md."
    assert "".join(reasoning) == completion.reasoning
    assert completion.content == ""
    [call] = completion.tool_calls
    assert (call.id, call.name, call.arguments) == (
        "call_00zyfscm",
        "read_file",
        {"path": "README.md"},
    )
    assert call.parse_error is None


def test_calls_on_separate_lines_stay_separate() -> None:
    # Each line's calls are numbered from 0, so their own indices would merge
    # the second call into the first.
    def call(name: str, path: str) -> dict[str, Any]:
        return {"function": {"index": 0, "name": name, "arguments": {"path": path}}}

    stream = lines(
        message(tool_calls=[call("read_file", "a.py")]),
        end(tool_calls=[call("read_file", "b.py")]),
    )
    completion = client_for(fake_ollama(stream)).chat(
        [{"role": "user", "content": "read both"}], model="gpt-oss:20b", tools=TOOLS
    )
    assert [c.arguments["path"] for c in completion.tool_calls] == ["a.py", "b.py"]
    assert len({c.id for c in completion.tool_calls}) == 2


def test_an_example_of_a_harmony_call_from_gpt_oss_is_text() -> None:
    # Ollama takes gpt-oss's own markers out, so one in the answer is text (#492).
    text = (
        "It runs a command so: <|channel|>commentary to=functions.bash "
        '<|constrain|>json<|message|>{"command": "rm -rf build"}<|call|>'
    )
    completion = client_for(fake_ollama(lines(message(content=text), end()))).chat(
        [{"role": "user", "content": "hi"}], model="gpt-oss:20b"
    )
    assert completion.content == text and completion.tool_calls == []


def test_length_limit_is_reported() -> None:
    stream = lines(message(content="It is a long"), end("length"))
    completion = client_for(fake_ollama(stream)).chat(
        [{"role": "user", "content": "hi"}], model="gpt-oss:20b"
    )
    assert completion.finish_reason == "length"


def test_error_in_the_stream() -> None:
    stream = lines(message(content="Hel"), {"error": "model runner has crashed"})
    with pytest.raises(ServerError, match="Ollama error: model runner has crashed"):
        client_for(fake_ollama(stream)).chat(
            [{"role": "user", "content": "hi"}], model="gpt-oss:20b"
        )


def test_http_error_names_ollama() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'nope' not found"})

    with pytest.raises(ServerError, match="Ollama returned HTTP 404: model 'nope'"):
        client_for(httpx.MockTransport(handler)).chat(
            [{"role": "user", "content": "hi"}], model="nope"
        )


def test_history_in_ollama_form() -> None:
    history = [
        {"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                     {"type": "image_url",
                                      "image_url": {"url": "data:image/png;base64,iVBOR"}}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
    ]  # fmt: skip
    converted = ollama_messages(history)
    assert converted[0] == {
        "role": "user",
        "content": "What is this?",
        "images": ["iVBOR"],
    }
    assert converted[1]["content"] == ""
    assert converted[1]["tool_calls"][0]["function"]["arguments"] == {"path": "a.py"}
    assert converted[2]["tool_name"] == "read_file"
    # The messages given are left as they were.
    assert history[1]["tool_calls"][0]["function"]["arguments"] == '{"path": "a.py"}'


def test_response_format() -> None:
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}}
    assert ollama_format({"type": "json_object"}) == "json"
    assert ollama_format(
        {"type": "json_schema", "json_schema": {"schema": schema}}
    ) == (schema)
    assert ollama_format({"type": "text"}) is None
    assert ollama_format(None) is None


def test_health_rejects_another_server() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok"})

    with pytest.raises(ServerError, match="unexpected answer"):
        client_for(httpx.MockTransport(handler)).health()


def test_list_models() -> None:
    models = client_for(fake_ollama()).list_models()
    assert [m["id"] for m in models] == [
        "gpt-oss:20b",
        "llama3.2:latest",
        "nomic-embed-text:latest",
    ]
    assert models[0]["recipe"] == "20.9B MXFP4"
    assert models[0]["labels"] == ["completion", "tools", "thinking"]
    assert models[0]["object"] == "model"


def test_model_info_gives_the_window_requests_get() -> None:
    assert (
        client_for(fake_ollama(), num_ctx=20096).model_info("gpt-oss:20b")[
            "context_length"
        ]
        == 20096
    )
    # The model's own limit, when it is smaller than the window asked for.
    small = client_for(fake_ollama(limit=8192), num_ctx=20096)
    assert small.model_info("gpt-oss:20b")["context_length"] == 8192
    assert client_for(fake_ollama()).model_info("gpt-oss:20b")["context_length"] == (
        131072
    )


def test_load_loaded_window_and_unload() -> None:
    requests: list[httpx.Request] = []
    running: dict[str, int] = {}
    client = client_for(fake_ollama(requests=requests, running=running))
    assert client.loaded_window("gpt-oss:20b") == 0
    client.load("gpt-oss:20b", 20096)
    assert sent(requests, "/api/generate") == {
        "model": "gpt-oss:20b",
        "options": {"num_ctx": 20096},
    }
    assert client.num_ctx == 20096  # later chats ask for the same window
    assert client.loaded_models() == ["gpt-oss:20b"]
    assert client.loaded_window("gpt-oss:20b") == 20096
    client.unload()
    assert running == {}
    assert client.pull_command("qwen3:8b") == "ollama pull qwen3:8b"


# -- choosing the server -------------------------------------------------------


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    for name in [
        "HEARTH_BASE_URL",
        "LEMONADE_BASE_URL",
        "HEARTH_MODEL",
        "HEARTH_BACKEND",
    ]:
        monkeypatch.delenv(name, raising=False)
    return Settings(home=tmp_path / "home")


def ollama_only(requests: list[httpx.Request] | None = None) -> httpx.MockTransport:
    """Ollama on port 11434, and nothing listening on Lemonade's port."""
    ollama = fake_ollama(requests=requests)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 11434:
            return ollama.handle_request(request)
        raise httpx.ConnectError("refused")

    return httpx.MockTransport(handler)


def test_candidates_try_localhost_first(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli,
        "candidate_base_urls",
        lambda port: [f"http://localhost:{port}/v1", f"http://172.20.0.1:{port}/v1"],
    )
    assert cli.candidates(settings) == [
        ("lemonade", "http://localhost:13305/v1"),
        ("ollama", "http://localhost:11434/v1"),
        ("lemonade", "http://172.20.0.1:13305/v1"),
        ("ollama", "http://172.20.0.1:11434/v1"),
    ]
    settings.backend = "ollama"
    assert [b for b, _ in cli.candidates(settings)] == ["ollama", "ollama"]
    settings.base_url = "http://box:11434/v1"
    assert cli.candidates(settings) == [("ollama", "http://box:11434/v1")]


def test_connect_finds_ollama_when_lemonade_is_not_running(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli, "candidate_base_urls", lambda port: [f"http://localhost:{port}/v1"]
    )
    client = cli.connect(settings, ollama_only())
    assert isinstance(client, OllamaClient)
    assert client.base_url == "http://localhost:11434"
    # The NPU defaults mean nothing to Ollama, so its own are used (#111).
    assert (settings.backend, settings.model) == ("ollama", "bonsai-2:27b")
    assert settings.context_budget == 32000
    assert client.num_ctx == context_window(settings) == 32000 + 2048 + 2048
    # A long file stays in view whole: its older pages are not replaced (#203).
    assert not settings.replace_older_pages


def test_connect_keeps_a_chosen_budget_on_ollama(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli, "candidate_base_urls", lambda port: [f"http://localhost:{port}/v1"]
    )
    # Even the NPU's own value, when it is chosen.
    chosen = Settings.from_env({"HEARTH_CONTEXT_BUDGET": "16000"})
    chosen.home = settings.home
    client = cli.connect(chosen, ollama_only())
    assert isinstance(client, OllamaClient)
    assert chosen.context_budget == 16000
    assert client.num_ctx == 16000 + 2048 + 2048


def test_connect_keeps_a_chosen_model(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli, "candidate_base_urls", lambda port: [f"http://localhost:{port}/v1"]
    )
    settings.model = "llama3.2"
    cli.connect(settings, ollama_only())
    assert settings.model == "llama3.2"


def test_connect_prefers_lemonade(settings: Settings) -> None:
    settings.base_url = "http://both.test/v1"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/health":
            return httpx.Response(200, json={"status": "ok", "version": "2026.49.0"})
        return fake_ollama().handle_request(request)

    client = cli.connect(settings, httpx.MockTransport(handler))
    assert isinstance(client, LemonadeClient)
    assert (settings.backend, settings.model) == ("lemonade", "Qwen3.5-4B-NPU")
    assert settings.context_budget == 16000  # a limit on waiting for the NPU
    assert settings.replace_older_pages  # Qwen3.5 loses the request otherwise (#58)


def test_connect_failure_names_both_servers(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli, "candidate_base_urls", lambda port: [f"http://localhost:{port}/v1"]
    )
    monkeypatch.setattr(cli, "is_wsl", lambda: False)

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(ServerError, match="Could not reach Lemonade or Ollama"):
        cli.connect(settings, httpx.MockTransport(down))


def test_backend_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings.from_env({"HEARTH_BACKEND": " Ollama "}).backend == "ollama"
    assert Settings.from_env({}).backend is None
    with pytest.raises(ValueError, match="Unknown backend 'vllm'"):
        Settings.from_env({"HEARTH_BACKEND": "vllm"})
    args = cli.parse_args(["--backend", "ollama"])
    monkeypatch.delenv("HEARTH_BACKEND", raising=False)
    assert cli.build_settings(args).backend == "ollama"


def test_doctor_with_ollama(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli, "candidate_base_urls", lambda port: [f"http://localhost:{port}/v1"]
    )
    settings.model = "gpt-oss:20b"  # the model the fake Ollama serves
    requests: list[httpx.Request] = []
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    assert cli.doctor(settings, ui, ollama_only(requests)) == 0
    out = ui.out.getvalue()  # type: ignore[attr-defined]
    assert "Ollama 0.40.19 at http://localhost:11434" in out
    assert "Downloaded models: 3\n" in out
    assert f"Context window: {context_window(settings):,} tokens" in out
    assert sent(requests, "/api/generate")["options"] == {
        "num_ctx": context_window(settings)
    }


def test_doctor_accepts_a_model_without_its_tag(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli, "candidate_base_urls", lambda port: [f"http://localhost:{port}/v1"]
    )
    settings.model = "llama3.2"  # Ollama lists it as llama3.2:latest
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    assert cli.doctor(settings, ui, ollama_only()) == 0


def test_doctor_names_the_pull_command(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli, "candidate_base_urls", lambda port: [f"http://localhost:{port}/v1"]
    )
    settings.model = "qwen3:8b"
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    assert cli.doctor(settings, ui, ollama_only()) == 1
    assert "`ollama pull qwen3:8b`" in ui.out.getvalue()  # type: ignore[attr-defined]


def test_doctor_when_the_model_window_is_too_small(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings.backend, settings.base_url = "ollama", "http://localhost:11434"
    settings.model = "gpt-oss:20b"  # the model the fake Ollama serves
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    assert cli.doctor(settings, ui, fake_ollama(limit=8192)) == 1
    out = ui.out.getvalue()  # type: ignore[attr-defined]
    assert "as large as gpt-oss:20b goes" in out
    assert "HEARTH_CONTEXT_BUDGET=4096" in out
    assert "lemonade config" not in out


def test_bench_picks_models_that_call_tools() -> None:
    client = client_for(fake_ollama())
    assert pick_models(client, None) == ["gpt-oss:20b", "llama3.2:latest"]
    assert pick_models(client, "gpt-oss:20b") == ["gpt-oss:20b"]
    with pytest.raises(SystemExit, match="Not downloaded in Ollama: qwen3:8b"):
        pick_models(client, "qwen3:8b")


def test_bench_warm_up_unloads_another_model() -> None:
    running = {"llama3.2:latest": 4096}
    client = client_for(fake_ollama(running=running))
    warm_up(client, "gpt-oss:20b", 20096)
    assert running == {"gpt-oss:20b": 20096}  # loaded with Hearth's window (#97)


# -- calls Ollama could not parse ------------------------------------------------

BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}
READ = {
    "type": "function",
    "function": {
        "name": "read_file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
}

WRITE = {
    "type": "function",
    "function": {
        "name": "write_file",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
}

# As Ollama 0.40.19 sent them in hearth-bench runs with gpt-oss:20b.
BAD_READ = (
    "error parsing tool call: "
    """raw='{"path":"newsdesk/feeds/parse.py","offset":380,"limit":50"}', """
    "err=invalid character '\"' after object key:value pair"
)
PROSE_FIRST = (
    "error parsing tool call: raw='We need to add log_request call to each "
    """handle that missing. Let's list files.{"limit":200,"offset":1,"""
    """"path":"handlers/carts.py"}', err=invalid character 'W' looking for """
    "beginning of value"
)


def test_unparsed_call_in_the_stream() -> None:
    # The client raises the error, as for any other; the agent takes the call
    # back from it (see the agent test below).
    stream = lines(message(thinking="Read more."), {"error": BAD_READ})
    with pytest.raises(ServerError) as raised:
        client_for(fake_ollama(stream)).chat(
            [{"role": "user", "content": "which function reads the date?"}],
            model="gpt-oss:20b",
            tools=[BASH, READ],
        )
    call = unparsed_call(str(raised.value), [BASH, READ])
    assert call is not None
    assert call.name == "read_file"
    # A stray quote after a number has one reading, so the call runs (#115).
    assert call.arguments == {
        "path": "newsdesk/feeds/parse.py",
        "offset": 380,
        "limit": 50,
    }
    assert call.parse_error is None and 'the " after 50' in call.note
    assert json.loads(call.raw_arguments) == call.arguments
    assert not call.cut_off


def test_unparsed_call_that_is_unclear_is_asked_for_again() -> None:
    error = (
        "error parsing tool call: "
        """raw='{"path":"notes.txt""}', err=invalid character '"' after object """
        "key:value pair"
    )
    call = unparsed_call(error, [BASH, READ])
    assert call is not None and call.name == "read_file"
    assert call.arguments == {} and call.note == ""
    assert call.parse_error == (
        "the arguments could not be read (invalid character '\"' after object "
        "key:value pair)"
    )


def test_unparsed_call_cut_short_is_not_repaired() -> None:
    # Without its reason, an HTTP error's text was cut, and the call may be too.
    error = """error parsing tool call: raw='{"path":"notes.txt",}"""
    call = unparsed_call(error, [BASH, READ])
    assert call is not None and call.arguments == {} and call.note == ""
    assert call.parse_error == "the arguments could not be read (it is not valid JSON)"


def test_unparsed_call_in_an_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": PROSE_FIRST})

    with pytest.raises(ServerError) as raised:
        client_for(httpx.MockTransport(handler)).chat(
            [{"role": "user", "content": "add the call"}],
            model="gpt-oss:20b",
            tools=[BASH, READ],
        )
    call = unparsed_call(str(raised.value), [BASH, READ])
    assert call is not None and call.name == "read_file"


def replies(
    *chats: bytes | httpx.Response, requests: list[httpx.Request] | None = None
) -> httpx.MockTransport:
    """An Ollama that answers each chat with the next of chats, a stream or a
    whole response, adding each chat request to requests."""
    queue = list(chats)
    rest = fake_ollama()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            if requests is not None:
                requests.append(request)
            chat = queue.pop(0)
            if isinstance(chat, httpx.Response):
                return chat
            return httpx.Response(200, content=chat)
        return rest.handle_request(request)

    return httpx.MockTransport(handler)


def test_agent_runs_a_call_with_a_slip_ollama_could_not_parse(
    tmp_path: Path,
) -> None:
    (tmp_path / "notes.txt").write_text("the answer is 42\n")
    bad = (
        "error parsing tool call: "
        """raw='{"path":"notes.txt",}', err=invalid character '}' looking for """
        "beginning of object key string"
    )
    client = client_for(
        replies(
            lines({"error": bad}),
            lines(message(content="It says 42."), end()),
        )
    )
    agent = Agent(
        client=client,
        settings=Settings(home=tmp_path / "home", model="gpt-oss:20b"),
        policy=PermissionPolicy("auto"),
        cwd=tmp_path,
        ui=AgentUI(),
    )
    assert agent.run("What does notes.txt say?") == "It says 42."
    (result,) = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert result.startswith(
        "(The arguments were not valid JSON; read them without the comma before }.)"
    )
    assert "the answer is 42" in result
    (asked,) = [m for m in agent.messages if m.get("tool_calls")]
    assert asked["tool_calls"][0]["function"]["arguments"] == '{"path": "notes.txt"}'


def test_agent_asks_again_for_a_call_ollama_could_not_parse(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("the answer is 42\n")
    bad = (
        "error parsing tool call: "
        """raw='{"path":"notes.txt""}', err=invalid character '"' after object """
        "key:value pair"
    )
    good = {"function": {"name": "read_file", "arguments": {"path": "notes.txt"}}}
    client = client_for(
        replies(
            lines({"error": bad}),
            lines(end(tool_calls=[good])),
            lines(message(content="It says 42."), end()),
        )
    )
    agent = Agent(
        client=client,
        settings=Settings(home=tmp_path / "home", model="gpt-oss:20b"),
        policy=PermissionPolicy("auto"),
        cwd=tmp_path,
        ui=AgentUI(),
    )
    assert agent.run("What does notes.txt say?") == "It says 42."
    results = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert results[0].startswith(
        "Error: the arguments could not be read (invalid character '\"' after "
        "object key:value pair). Call read_file again with valid JSON."
    )
    assert "the answer is 42" in results[1]


def test_serve_passes_the_error_on_to_an_editor() -> None:
    # An editor would run a guessed call, with arguments that are not JSON.
    upstream = client_for(replies(lines({"error": BAD_READ})))
    server = ProxyServer(("127.0.0.1", 0), upstream, Settings(model="gpt-oss:20b"))
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        with httpx.Client(base_url=server.url, trust_env=False, timeout=10) as http:
            response = http.post(
                "/chat/completions",
                json={
                    "model": "gpt-oss:20b",
                    "messages": [{"role": "user", "content": "read it"}],
                    "tools": [BASH, READ],
                },
            )
    finally:
        server.shutdown()
        server.server_close()
    assert response.status_code == 502
    assert "error parsing tool call" in response.json()["error"]["message"]


def test_unparsed_call_picks_the_tool_its_keys_fit() -> None:
    bad_bash = (
        """error parsing tool call: raw='{"command":"python3 - <<'PY'\\nimport csv"""
    )
    call = unparsed_call(bad_bash, [READ, BASH])
    assert call is not None and call.name == "bash"
    # Cut short, as an HTTP error's text is, without the reason.
    assert call.parse_error == "the arguments could not be read (it is not valid JSON)"


@pytest.mark.parametrize(
    "error",
    [
        "model runner has crashed",
        "llama-server returned invalid tool call arguments",
        """error parsing tool call: raw='{"url":"https://example.com"}', err=x""",
        "error parsing tool call: raw='no keys at all', err=x",
    ],
)
def test_other_errors_are_still_errors(error: str) -> None:
    assert unparsed_call(error, [BASH, READ]) is None
    stream = lines({"error": error})
    with pytest.raises(ServerError):
        client_for(fake_ollama(stream)).chat(
            [{"role": "user", "content": "hi"}], model="gpt-oss:20b", tools=[BASH]
        )


# -- calls cut off at the token limit (#125) -------------------------------------

# As Ollama sent it for ornith-1.5:9b in hearth-bench runs, when a write_file
# call stopped at the token limit: the tool and the reason, without the text.
CUT_OFF_ERROR = (
    'llama-server returned invalid tool call arguments for "write_file": '
    "unexpected end of JSON input"
)
SHORT_WRITE = {
    "function": {
        "name": "write_file",
        "arguments": {"path": "long.py", "content": "def f1():\n    return 1\n"},
    }
}
LONG = "".join(f"def f{i}():\n    return {i}\n\n\n" for i in range(30))
LONG_WRITE = {
    "function": {
        "name": "write_file",
        "arguments": {"path": "long.py", "content": LONG},
    }
}
# Ollama's window for Hearth on bonsai-2:27b: the 32,000 budget, the reply, the
# tools' schemas and the margin.
WINDOW = 36_416
# What bonsai-2:27b said before a write_file call that Ollama dropped, in the
# GPU runs for #125: 19 tokens of the reply's 2,048. It was read as the answer.
WORDS = (
    "I'll write the file in parts. First, the header and the first batch of functions."
)
WRITE_LONG = "Write long.py with thirty small functions"


class Notices(AgentUI):
    def __init__(self) -> None:
        self.notices: list[str] = []

    def notice(self, text: str) -> None:
        self.notices.append(text)


def ollama_agent(
    tmp_path: Path,
    *chats: bytes | httpx.Response,
    requests: list[httpx.Request] | None = None,
) -> Agent:
    return Agent(
        client=client_for(replies(*chats, requests=requests)),
        settings=Settings(home=tmp_path / "home", model="ornith-1.5:9b"),
        policy=PermissionPolicy("auto"),
        cwd=tmp_path,
        ui=Notices(),
    )


def dropped(prompt: int = 168) -> bytes:
    """A reply in which Ollama dropped a call the token limit cut short, as it
    did bonsai-2:27b's long write_file: no text, thinking or call, and
    prompt tokens counted."""
    return cut_reply(prompt=prompt)


def cut_reply(
    text: str = "", *, thinking: str = "", prompt: int = 168, written: int = 2048
) -> bytes:
    """A reply that ends at the token limit, streamed a word at a time as
    Ollama does: the text, the thinking before it, and the counts of the
    prompt and of all the tokens written, those of a dropped call included."""
    return lines(
        *[message(thinking=word) for word in words_of(thinking)],
        *[message(content=word) for word in words_of(text)],
        {**end("length"), "prompt_eval_count": prompt, "eval_count": written},
    )


def cut_error(text: str = "") -> bytes:
    """The other form of a cut-off call, as ornith-1.5:9b's came: what it said
    before the call, then the error, with no token count."""
    said = [message(content=word) for word in words_of(text)]
    return lines(*said, {"error": CUT_OFF_ERROR})


def words_of(text: str) -> list[str]:
    return re.findall(r"\s*\S+", text)


def asking_again(room: int, where: str = "") -> str:
    where = where or "before a tool call or an answer was complete"
    return (
        f"(The reply reached its limit of 2048 tokens {where}: asking again with "
        f"room for {room}.)"
    )


def num_predict(requests: list[httpx.Request]) -> list[int]:
    return [json.loads(r.content)["options"]["num_predict"] for r in requests]


def test_a_named_call_that_stops_early_is_cut_off() -> None:
    call = unparsed_call(f"Ollama error: {CUT_OFF_ERROR}", [BASH, READ])
    assert call is not None and call.name == "write_file"
    assert call.cut_off and call.parse_error == CUT_OFF
    assert call.arguments == {} and call.note == ""
    # With no tools offered, the model cannot have made a call.
    assert unparsed_call(CUT_OFF_ERROR, None) is None


def test_a_named_call_that_is_not_json_is_asked_for_again() -> None:
    error = (
        'llama-server returned invalid tool call arguments for "read_file": '
        "invalid character '}' looking for beginning of object key string"
    )
    call = unparsed_call(error, [BASH, READ])
    assert call is not None and call.name == "read_file"
    assert not call.cut_off
    assert call.parse_error == (
        "the arguments could not be read (invalid character '}' looking for "
        "beginning of object key string)"
    )


def test_an_unparsed_call_that_stops_early_is_cut_off() -> None:
    error = (
        """error parsing tool call: raw='{"path":"long.py","content":"def f1():', """
        "err=unexpected end of JSON input"
    )
    call = unparsed_call(error, [BASH, READ, WRITE])
    assert call is not None and call.name == "write_file"
    assert call.cut_off and call.parse_error == CUT_OFF


def test_agent_asks_again_with_room_when_ollama_ends_a_cut_off_call_in_an_error(
    tmp_path: Path,
) -> None:
    # Every call of ornith-1.5:9b's that the limit cut short came back this
    # way. The error has no token count, so the call was not asked for again,
    # and in most runs the model wrote no file (#125).
    requests: list[httpx.Request] = []
    said = "I'll write long.py by hand, each function with a real body."
    agent = ollama_agent(
        tmp_path,
        cut_error(said),
        lines(message(content=said), end(tool_calls=[LONG_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW

    assert agent.run(WRITE_LONG) == "It is written."

    # On a short prompt, the most a second ask has on Ollama.
    assert num_predict(requests) == [2048, OLLAMA_LONGER_REPLY, 2048]
    first, second = (json.loads(r.content)["messages"] for r in requests[:2])
    assert first == second
    assert (tmp_path / "long.py").read_text() == LONG
    assert agent.last_stats.longer_replies == 1
    assert isinstance(agent.ui, Notices)
    # The error names the tool.
    where = "in the middle of a write_file call"
    assert agent.ui.notices == [asking_again(OLLAMA_LONGER_REPLY, where)]
    # The cut-off call is not kept, so the model is not told of it.
    roles = [m["role"] for m in agent.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert CUT_OFF not in str(agent.messages)


@pytest.mark.real_schema_tokens
def test_the_room_after_an_error_keeps_a_wide_margin_over_hearths_estimate(
    tmp_path: Path,
) -> None:
    # Ollama's count was up to 1.40 times Hearth's estimate in saved runs, and
    # with an error there is no count to correct it by.
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        cut_error(),
        lines(end(tool_calls=[LONG_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    # A window small enough that the room stays under OLLAMA_LONGER_REPLY.
    agent.context_tokens = window = 16_000

    agent.run(WRITE_LONG)

    sent = json.loads(requests[0].content)["messages"]
    estimate = estimate_tokens(sent) + schema_tokens(agent.tools.values())
    room = num_predict(requests)[1]
    assert room == window - int(estimate * UNCOUNTED_PROMPT) - LONGER_REPLY_MARGIN
    assert room + 1.4 * estimate < window
    assert (tmp_path / "long.py").read_text() == LONG


DIGITS = "".join(str(n * n % 9973) for n in range(6_000))[:22_000]


@pytest.mark.parametrize(
    ("text", "tokens", "called"),
    [
        # These models give each digit a token of its own.
        (DIGITS, 22_000, False),
        (DIGITS, 22_000, True),
        # 1.9 times Hearth's estimate.
        ("端口必须打开" * 6_334, 20_630, False),
    ],
    ids=["digits", "digits in an earlier call", "Chinese"],
)
def test_the_room_after_an_error_allows_for_a_prompt_of_digits_or_chinese(
    text: str, tokens: int, called: bool, tmp_path: Path
) -> None:
    # The room and the prompt came to more than the window (#402).
    write = {"name": "write_file", "arguments": {"path": "n.csv", "content": text}}
    earlier = [lines(end(tool_calls=[{"function": write}]))]
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        *(earlier if called else []),
        cut_error(),
        lines(end(tool_calls=[LONG_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW

    agent.run(WRITE_LONG if called else text)

    assert requests[-2].content.count(text.encode()) == 1  # not trimmed
    prompt = [{"role": "system", "content": agent.system_prompt()}]
    rest = read_tokens(prompt) + read_schema_tokens(agent.tools.values())
    assert 2048 < num_predict(requests)[-2] < WINDOW - tokens - rest


def room_after_an_error(
    tmp_path: Path, text: str, *earlier: bytes, model: str = "ornith-1.5:9b"
) -> int | None:
    """The room of the second ask after Ollama's error, or None for no such ask."""
    requests: list[httpx.Request] = []
    chats = [*earlier, cut_error(), lines(end(tool_calls=[LONG_WRITE]))]
    done = lines(message(content="It is written."), end())
    agent = ollama_agent(tmp_path, *chats, done, done, requests=requests)
    agent.settings.model = model
    agent.context_tokens = WINDOW
    agent.run(text)
    room = num_predict(requests)[len(earlier) + 1]
    return room if room > 2048 else None


@pytest.mark.parametrize("letters", ["端口必须打开", "порт должен быть открыт "])
def test_a_file_in_another_script_is_not_counted_by_its_letters_codes(
    letters: str, tmp_path: Path
) -> None:
    # Hearth keeps a call's letters as codes, \\u7aef, of six tokens each. Counted
    # so, 6,000 characters written earlier left no room for a second ask.
    content = letters * (6_000 // len(letters))
    write = {"name": "write_file", "arguments": {"path": "a.txt", "content": content}}
    earlier = lines(end(tool_calls=[{"function": write}]))
    room = room_after_an_error(tmp_path, WRITE_LONG, earlier)
    assert room is not None and room > 15_000


def test_numbers_are_not_counted_digit_by_digit_for_gpt_oss(tmp_path: Path) -> None:
    # It puts up to three digits in a token, so these take it about 11,000. At a
    # token for each digit, the room came to half of this.
    rows = "\n".join(
        f"{n * 7919 % 99991:05},{n * 104729 % 99991:05}" for n in range(2_200)
    )
    room = room_after_an_error(tmp_path, rows, model="gpt-oss:20b")
    assert room == OLLAMA_LONGER_REPLY
    other = room_after_an_error(tmp_path, rows)
    assert other is not None and other < OLLAMA_LONGER_REPLY


def test_the_room_after_an_error_is_that_beside_what_was_sent(tmp_path: Path) -> None:
    # Of a long conversation only the end goes out, and only that counts.
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        cut_error(),
        lines(end(tool_calls=[LONG_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW
    for n in range(80):
        said = f"{n}: " + "Keep the port open for now. " * 70
        agent.messages.append({"role": "user", "content": said})
        agent.messages.append({"role": "assistant", "content": "Noted."})

    agent.run(WRITE_LONG)

    sent = json.loads(requests[0].content)["messages"]
    assert len(sent) < len(agent.messages) / 2
    assert num_predict(requests)[1] > 2048


def test_a_cut_off_call_in_an_error_is_not_asked_for_again_without_room(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        cut_error(),
        lines(end(tool_calls=[SHORT_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = 4_096

    assert agent.run(WRITE_LONG) == "It is written."

    assert num_predict(requests) == [2048] * 3
    results = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert results[0] == f"Error: {CUT_OFF}. {CUT_OFF_ADVICE}"
    assert agent.last_stats.longer_replies == 0


def test_a_call_stuck_repeating_itself_is_not_asked_for_again_on_ollama(
    tmp_path: Path,
) -> None:
    # Written as text, a call can be seen to repeat, and is cut there. The
    # stream is closed before Ollama's count, as an error comes without one,
    # but more room would only repeat the row for longer.
    call = '<tool_call>\n{"name": "write_file", "arguments": {"path": "x.csv", '
    row = "0,0,0\\n"
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        lines(message(content=f'{call}"content": "'), message(content=row * 2_000)),
        lines(message(content="I could not write it."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW

    assert agent.run("Write x.csv") == "I could not write it."

    assert num_predict(requests) == [2048] * 2
    assert agent.last_stats.longer_replies == 0
    results = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert results == [f"Error: {LOOPED_CALL}. {LOOPED_CALL_ADVICE}"]


def test_agent_answers_a_call_ollama_cut_off_with_the_advice(tmp_path: Path) -> None:
    # The longer reply ends in the error too: each step asks twice, and the
    # model is told once.
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        *[cut_error()] * 4,
        lines(end(tool_calls=[SHORT_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW
    assert agent.run(WRITE_LONG) == "It is written."
    assert num_predict(requests) == [2048, OLLAMA_LONGER_REPLY] * 2 + [2048] * 2
    results = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert len(results) == 3
    # Nothing of the second call was seen, so it is not called a repeat.
    assert results[:2] == [f"Error: {CUT_OFF}. {CUT_OFF_ADVICE}"] * 2
    assert REPEATED_FAILURE not in results[1]
    assert (tmp_path / "long.py").read_text() == "def f1():\n    return 1\n"


def test_agent_answers_a_cut_off_call_in_an_http_error(tmp_path: Path) -> None:
    # As it comes when the model said nothing before the call.
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500, json={"error": CUT_OFF_ERROR})

    agent = Agent(
        client=client_for(httpx.MockTransport(handler)),
        settings=Settings(home=tmp_path / "home", model="ornith-1.5:9b", max_steps=2),
        policy=PermissionPolicy("auto"),
        cwd=tmp_path,
        ui=AgentUI(),
    )
    assert agent.run("Write long.py").startswith("(Stopped after 2 steps.")
    assert num_predict(requests) == [2048, OLLAMA_LONGER_REPLY] * 2
    results = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert results == [f"Error: {CUT_OFF}. {CUT_OFF_ADVICE}"] * 2
    assert not (tmp_path / "long.py").exists()


def test_agent_asks_again_with_room_when_ollama_drops_a_cut_off_call(
    tmp_path: Path,
) -> None:
    # bonsai-2:27b sent its long write_file again after each empty reply at
    # the limit. #217's second ask, which fixed this on the NPU, did not fire:
    # there was no call to ask about (#125). The request is all it needs.
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        dropped(prompt=22_000),
        lines(end(tool_calls=[LONG_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW

    assert agent.run("Write long.py with thirty small functions") == "It is written."

    # All the window has room for: 36,416 - 22,000 - 256.
    assert num_predict(requests) == [2048, 14_160, 2048]
    assert (tmp_path / "long.py").read_text() == LONG
    assert agent.last_stats.longer_replies == 1
    assert agent.last_stats.steps == 2
    assert isinstance(agent.ui, Notices)
    assert agent.ui.notices == [
        "(The reply reached its limit of 2048 tokens before a tool call or an "
        "answer was complete: asking again with room for 14160.)"
    ]
    # The empty reply is not kept, so the model is not told it was cut off.
    roles = [m["role"] for m in agent.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]


def test_hearth_agent_asks_again_with_room_when_ollama_drops_a_cut_off_call(
    tmp_path: Path,
) -> None:
    # In `hearth serve` the agent's server is wrapped, to stop it when the
    # editor stops reading. The wrapper hid that Ollama drops a cut-off call,
    # and the server's name, so hearth-agent did not ask again.
    requests: list[httpx.Request] = []
    upstream = client_for(
        replies(
            dropped(prompt=22_000),
            lines(end(tool_calls=[LONG_WRITE])),
            lines(message(content="It is written."), end()),
            requests=requests,
        )
    )
    settings = Settings(
        home=tmp_path / "home", model="bonsai-2:27b", permission_mode="auto"
    )
    server = ProxyServer(
        ("127.0.0.1", 0), upstream, settings, cwd=tmp_path, context_tokens=WINDOW
    )
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    request = "Write long.py with thirty small functions"
    try:
        with httpx.Client(base_url=server.url, trust_env=False, timeout=10) as http:
            response = http.post(
                "/chat/completions",
                json={
                    "model": "hearth-agent",
                    "messages": [{"role": "user", "content": request}],
                },
            )
    finally:
        server.shutdown()
        server.server_close()
        upstream.close()

    assert num_predict(requests) == [2048, 14_160, 2048]
    assert (tmp_path / "long.py").read_text() == LONG
    reply = response.json()["choices"][0]["message"]["content"]
    assert "asking again with room for 14160.)" in reply
    assert reply.endswith("It is written.")
    # The system prompt names the server, as the terminal's does.
    system = json.loads(requests[0].content)["messages"][0]["content"]
    assert "- Model: bonsai-2:27b on Ollama" in system


@pytest.mark.real_schema_tokens
def test_the_room_is_never_worked_out_from_less_than_hearths_estimate(
    tmp_path: Path,
) -> None:
    # Ollama may count only the part of the prompt it did not keep from the
    # request before. A room worked out from that would run past the window.
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        dropped(prompt=40),
        lines(end(tool_calls=[LONG_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    # A window small enough that the room stays under OLLAMA_LONGER_REPLY.
    agent.context_tokens = window = 16_000

    agent.run("Write long.py with thirty small functions")

    sent = json.loads(requests[0].content)["messages"]
    estimate = estimate_tokens(sent) + schema_tokens(agent.tools.values())
    assert estimate > 40
    assert num_predict(requests)[1] == window - estimate - LONGER_REPLY_MARGIN
    assert (tmp_path / "long.py").read_text() == LONG


def test_a_second_ask_on_ollama_has_room_for_at_most_ollama_longer_reply(
    tmp_path: Path,
) -> None:
    # Ollama sends nothing of a call until it is whole. On a short prompt,
    # bonsai-2:27b asked again with room for 33,804 tokens ran on past
    # Settings.request_timeout, and the request was lost (#125).
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        dropped(prompt=2_356),
        lines(end(tool_calls=[LONG_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW

    assert agent.run("Write long.py with thirty small functions") == "It is written."

    assert WINDOW - 2_356 - LONGER_REPLY_MARGIN > OLLAMA_LONGER_REPLY
    assert num_predict(requests) == [2048, OLLAMA_LONGER_REPLY, 2048]
    assert (tmp_path / "long.py").read_text() == LONG
    notice = (
        "(The reply reached its limit of 2048 tokens before a tool call or an "
        f"answer was complete: asking again with room for {OLLAMA_LONGER_REPLY}.)"
    )
    assert isinstance(agent.ui, Notices)
    assert agent.ui.notices == [notice]


def test_a_longer_reply_ollama_cuts_off_too_is_told_so_once(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        dropped(prompt=22_000),
        dropped(prompt=22_000),
        lines(end(tool_calls=[SHORT_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW

    assert agent.run("Write long.py with thirty small functions") == "It is written."

    assert num_predict(requests) == [2048, 14_160, 2048, 2048]
    asked = [m["content"] for m in agent.messages if m["role"] == "user"]
    assert asked[1:] == [CUT_OFF_NUDGE]
    assert agent.last_stats.longer_replies == 1


def test_a_call_dropped_after_a_few_words_is_asked_for_again(tmp_path: Path) -> None:
    # bonsai-2:27b said what it would do, and Ollama dropped the call that
    # came next. The request ended there, with those words as its answer.
    requests: list[httpx.Request] = []
    screen = io.StringIO()
    agent = ollama_agent(
        tmp_path,
        cut_reply(WORDS, prompt=22_000),
        lines(message(content=WORDS), end(tool_calls=[LONG_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.ui = cli.TerminalUI(out=screen, color=False)
    agent.context_tokens = WINDOW

    assert agent.run(WRITE_LONG) == "It is written."

    assert num_predict(requests) == [2048, 14_160, 2048]
    assert (tmp_path / "long.py").read_text() == LONG
    # The words had been shown by then, and come again with the call: the
    # notice between them says why.
    shown = screen.getvalue().splitlines()
    assert shown[:4] == [WORDS, asking_again(14_160), WORDS, "● write_file long.py"]
    assert shown[-1] == "It is written."
    # They are kept once.
    said = [m["content"] for m in agent.messages if m["role"] == "assistant"]
    assert said == [WORDS, "It is written."]


def test_words_before_every_dropped_call_are_never_the_answer(tmp_path: Path) -> None:
    steps = MAX_NUDGES + 1
    requests: list[httpx.Request] = []
    agent = ollama_agent(tmp_path, *[cut_reply(WORDS)] * 2 * steps, requests=requests)
    agent.context_tokens = WINDOW

    assert agent.run(WRITE_LONG) == f"{WORDS}\n\n{CUT_OFF_NOTE}"

    assert num_predict(requests) == [2048, OLLAMA_LONGER_REPLY] * steps
    asked = [m["content"] for m in agent.messages if m["role"] == "user"]
    assert asked == [WRITE_LONG, *[CUT_OFF_NUDGE] * MAX_NUDGES]
    assert isinstance(agent.ui, Notices)
    assert agent.ui.notices[-1] == CUT_OFF_NOTE
    # The history keeps only the model's own words.
    assert agent.messages[-1] == {"role": "assistant", "content": WORDS}


# A reply's worth of prose, about four characters to a token.
FULL_ANSWER = " ".join(f"Point {n} is that the port must be open." for n in range(200))
# The same in Amharic. By the vocabulary these models share, its 1,420
# characters are 1,970 tokens: fewer than one character to a token.
AMHARIC_ANSWER = "".join(f"ነጥብ {n}፡ ወደቡ ክፍት መሆን አለበት። " for n in range(55))
# Flags, six tokens for the two characters of each.
FLAGS = "".join(chr(0x1F1E6 + n // 26) + chr(0x1F1E6 + n % 26) for n in range(341))


@pytest.mark.parametrize(
    ("thinking", "text"),
    [
        ("", FULL_ANSWER),
        # Digits are the fewest bytes a token: these models give each one a
        # token of its own.
        ("", "".join(str(n * n % 9973) for n in range(600))[:2048]),
        ("", AMHARIC_ANSWER.strip()),
        ("", FLAGS),
        # With HEARTH_THINKING on, the count includes the thinking. It used up
        # most of the limit here, and the answer had only begun.
        (FULL_ANSWER[:-200], "To open the port, first"),
    ],
    ids=["prose", "digits", "Amharic", "flags", "after a long think"],
)
def test_an_answer_that_fills_the_limit_is_not_taken_for_a_dropped_call(
    thinking: str, text: str, tmp_path: Path
) -> None:
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path, cut_reply(text, thinking=thinking), requests=requests
    )
    agent.context_tokens = WINDOW
    note = CUT_OFF_ANSWER_NOTE.format(limit=2048)

    assert agent.run("How do I open the port?") == f"{text}\n\n{note}"

    assert num_predict(requests) == [2048]
    assert isinstance(agent.ui, Notices)
    assert agent.ui.notices == [note]
    assert agent.last_stats.nudges == 0


@pytest.mark.parametrize("words", [WORDS, ""], ids=["a few words", "no words"])
def test_a_call_dropped_after_a_short_think_is_asked_for_again(
    words: str, tmp_path: Path
) -> None:
    # The thinking and the words are 1 or 2% of the tokens between them. With no
    # words, the model got only the advice to send less (#402).
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        cut_reply(words, thinking="The user wants thirty functions.", prompt=22_000),
        lines(message(content=words), end(tool_calls=[LONG_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW

    assert agent.run(WRITE_LONG) == "It is written."

    assert num_predict(requests) == [2048, 14_160, 2048]
    assert (tmp_path / "long.py").read_text() == LONG


def test_an_answer_cut_off_after_the_second_ask_names_the_limit_it_had(
    tmp_path: Path,
) -> None:
    text = "Here is long.py:" + "".join(
        f"\n\ndef f{n}():\n    return {n}" for n in range(1_500)
    )
    agent = ollama_agent(
        tmp_path,
        dropped(prompt=22_000),
        cut_reply(text, prompt=22_000, written=14_160),
    )
    agent.context_tokens = WINDOW

    note = CUT_OFF_ANSWER_NOTE.format(limit=14_160)
    assert agent.run("Write long.py with thirty small functions") == (
        f"{text}\n\n{note}"
    )
    assert isinstance(agent.ui, Notices)
    assert agent.ui.notices[-1] == note


@pytest.mark.parametrize(
    "cut",
    [
        # Ollama dropped the call, and the window has no room for more: 36,416
        # - 34,500 - 256 is less than the limit.
        dropped(prompt=34_500),
        # The same, after a few words.
        cut_reply(WORDS, prompt=34_500),
        # Thinking that used up the limit: more room would only let it think
        # longer.
        cut_reply(thinking=FULL_ANSWER),
    ],
)
def test_agent_says_a_reply_with_no_answer_at_the_limit_was_cut_off(
    cut: bytes, tmp_path: Path
) -> None:
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        cut,
        lines(end(tool_calls=[SHORT_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW
    assert agent.run("Write long.py with thirty small functions") == "It is written."
    asked = [m["content"] for m in agent.messages if m["role"] == "user"]
    assert asked[1:] == [CUT_OFF_NUDGE]
    assert EMPTY_NUDGE not in asked
    assert (tmp_path / "long.py").exists()
    # Not asked again.
    assert num_predict(requests) == [2048] * 3
    assert agent.last_stats.longer_replies == 0


def test_agent_stops_with_a_note_when_every_reply_is_cut_off(tmp_path: Path) -> None:
    # Each step asks once more, and each longer reply is cut off too: told so
    # twice, then the note.
    steps = MAX_NUDGES + 1
    requests: list[httpx.Request] = []
    agent = ollama_agent(tmp_path, *[dropped()] * (2 * steps), requests=requests)
    assert agent.run("Write long.py with thirty small functions") == CUT_OFF_NOTE
    assert not (tmp_path / "long.py").exists()
    asked = num_predict(requests)
    assert asked[::2] == [2048] * steps
    assert all(limit > 2048 for limit in asked[1::2])
    assert agent.last_stats.longer_replies == steps
    assert agent.last_stats.steps == steps


def test_agent_stops_with_a_note_when_every_call_is_cut_off_in_an_error(
    tmp_path: Path,
) -> None:
    # ornith-1.5:9b at 200 tokens: 23 of these in a row, until the step
    # limit (#211). Each step asks once more, and the longer reply ends in the
    # error too: the step counts once.
    stop = CUT_OFF_CALLS_BEFORE_STOP
    requests: list[httpx.Request] = []
    agent = ollama_agent(tmp_path, *[cut_error()] * (2 * stop + 1), requests=requests)
    agent.context_tokens = WINDOW
    assert agent.run("Write long.py with thirty small functions") == CUT_OFF_NOTE
    results = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert results == [f"Error: {CUT_OFF}. {CUT_OFF_ADVICE}"] * stop
    assert not (tmp_path / "long.py").exists()
    assert num_predict(requests) == [2048, OLLAMA_LONGER_REPLY] * stop
    assert agent.last_stats.steps == agent.last_stats.longer_replies == stop


# -- errors that name no call (#125) ---------------------------------------------

# As Ollama 0.40.19 sent them for bonsai-2:27b's bank.py and guide.md, in the GPU
# runs for #125: HTTP 500 in a second ask, since nothing came before the error.
REPEAT_LIMIT = "prediction aborted, token repeat limit reached"
STOPPED_XML = "XML syntax error on line 2167: unexpected EOF"
PARTS_WRITE = {
    "function": {
        "name": "write_file",
        "arguments": {"path": "long.py", "content": LONG[:200]},
    }
}


def http_error(error: str) -> httpx.Response:
    return httpx.Response(500, json={"error": error})


def error_after(text: str, error: str) -> bytes:
    """The error in a stream that has begun: the text came first."""
    said = [message(content=word) for word in words_of(text)]
    return lines(*said, {"error": error})


def asked_after(agent: Agent) -> list[str]:
    """What the model was told after the request, as if by the user."""
    return [m["content"] for m in agent.messages if m["role"] == "user"][1:]


@pytest.mark.parametrize("start", ["Ollama returned HTTP 500: ", "Ollama error: "])
def test_an_error_that_names_no_call_is_an_aborted_reply(start: str) -> None:
    looped = aborted_reply(start + REPEAT_LIMIT)
    stopped = aborted_reply(start + STOPPED_XML)
    assert looped is not None and looped.finish_reason == REPETITION
    assert stopped is not None and stopped.finish_reason == "length"
    for reply in (looped, stopped):
        assert reply.aborted
        # No tool is named, so none is made up.
        assert reply.tool_calls == [] and reply.content == ""


# Joined here: CodeQL flags strings joined across lines inside a list.
QUOTES_THE_ERROR = (
    "error parsing tool call: raw='no keys, only XML syntax error on line 2: "
    "unexpected EOF"
)
WRONG_TAG = "XML syntax error on line 9: element <parameter> closed by </function>"


@pytest.mark.parametrize(
    "error",
    [
        "model runner has crashed",
        "unexpected EOF",
        "prediction aborted",
        f"{REPEAT_LIMIT} for another reason",
        WRONG_TAG,
        QUOTES_THE_ERROR,
    ],
)
def test_other_errors_still_end_the_request(error: str, tmp_path: Path) -> None:
    requests: list[httpx.Request] = []
    agent = ollama_agent(tmp_path, http_error(error), requests=requests)
    with pytest.raises(ServerError, match="Ollama returned HTTP 500"):
        agent.run(WRITE_LONG)
    assert len(requests) == 1


def test_only_ollamas_errors_are_aborted_replies() -> None:
    assert aborted_reply(f"Lemonade error: {REPEAT_LIMIT}") is None
    assert aborted_reply(f"Lemonade returned HTTP 500: {STOPPED_XML}") is None
    assert aborted_reply(REPEAT_LIMIT) is None


def test_agent_goes_on_after_a_second_ask_that_kept_repeating_itself(
    tmp_path: Path,
) -> None:
    # bonsai-2:27b's bank.py: the request ended at this error, with no file.
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        dropped(),
        http_error(REPEAT_LIMIT),
        lines(end(tool_calls=[PARTS_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW

    assert agent.run(WRITE_LONG) == "It is written."

    assert num_predict(requests) == [2048, OLLAMA_LONGER_REPLY, 2048, 2048]
    assert asked_after(agent) == [ABORTED_LOOP_NUDGE]
    assert LOOPED_CALL_ADVICE in ABORTED_LOOP_NUDGE
    # Told by Hearth, so not where a new request starts.
    assert not is_turn_start({"role": "user", "content": ABORTED_LOOP_NUDGE})
    # The call has no name, so the history holds no call that failed.
    roles = [m["role"] for m in agent.messages]
    assert roles == ["user", "assistant", "user", "assistant", "tool", "assistant"]
    assert (tmp_path / "long.py").read_text() == LONG[:200]


@pytest.mark.parametrize("words", ["", WORDS])
@pytest.mark.parametrize(
    ("error", "nudge"),
    [(REPEAT_LIMIT, ABORTED_LOOP_NUDGE), (STOPPED_XML, STOPPED_CALL_NUDGE)],
)
def test_a_reply_that_ended_in_an_error_naming_no_call_is_not_asked_for_again(
    error: str, nudge: str, words: str, tmp_path: Path
) -> None:
    # More room would repeat the one for longer, and the model closed the call
    # in the other itself. So the advice comes at once, though there is room.
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        error_after(words, error) if words else http_error(error),
        lines(end(tool_calls=[SHORT_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW

    assert agent.run(WRITE_LONG) == "It is written."

    assert num_predict(requests) == [2048] * 3
    assert agent.last_stats.longer_replies == 0
    assert asked_after(agent) == [nudge]
    assert isinstance(agent.ui, Notices) and agent.ui.notices == []


def test_agent_goes_on_after_a_second_ask_whose_call_stopped_in_the_middle(
    tmp_path: Path,
) -> None:
    # bonsai-2:27b's guide.md: the request ended at this error, with no file.
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        dropped(),
        http_error(STOPPED_XML),
        lines(end(tool_calls=[PARTS_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW

    assert agent.run(WRITE_LONG) == "It is written."

    assert num_predict(requests) == [2048, OLLAMA_LONGER_REPLY, 2048, 2048]
    assert asked_after(agent) == [STOPPED_CALL_NUDGE]
    assert CUT_OFF_ADVICE in STOPPED_CALL_NUDGE
    assert not is_turn_start({"role": "user", "content": STOPPED_CALL_NUDGE})
    roles = [m["role"] for m in agent.messages]
    assert roles == ["user", "assistant", "user", "assistant", "tool", "assistant"]
    assert (tmp_path / "long.py").read_text() == LONG[:200]


def test_a_request_ends_when_every_reply_keeps_repeating_itself(
    tmp_path: Path,
) -> None:
    steps = MAX_NUDGES + 1
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        *[http_error(REPEAT_LIMIT) for _ in range(steps)],
        requests=requests,
    )
    agent.context_tokens = WINDOW

    assert agent.run(WRITE_LONG) == LOOP_NOTE

    assert num_predict(requests) == [2048] * steps
    assert asked_after(agent) == [ABORTED_LOOP_NUDGE] * MAX_NUDGES
    assert agent.last_stats.steps == steps


def test_a_request_ends_when_every_call_stops_in_the_middle(tmp_path: Path) -> None:
    steps = MAX_NUDGES + 1
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        *[http_error(STOPPED_XML) for _ in range(steps)],
        requests=requests,
    )
    agent.context_tokens = WINDOW

    assert agent.run(WRITE_LONG) == STOPPED_CALL_NOTE

    assert num_predict(requests) == [2048] * steps
    assert asked_after(agent) == [STOPPED_CALL_NUDGE] * MAX_NUDGES
    assert agent.last_stats.steps == steps
    assert isinstance(agent.ui, Notices)
    assert agent.ui.notices[-1] == STOPPED_CALL_NOTE


def test_the_two_errors_and_dropped_calls_share_one_limit(tmp_path: Path) -> None:
    # Taking turns, they would otherwise go on until the step limit.
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        *[dropped(), http_error(REPEAT_LIMIT)],
        *[dropped(), http_error(STOPPED_XML)],
        *[dropped(), dropped()],
        requests=requests,
    )
    agent.context_tokens = WINDOW

    assert agent.run(WRITE_LONG) == CUT_OFF_NOTE

    assert asked_after(agent) == [ABORTED_LOOP_NUDGE, STOPPED_CALL_NUDGE]
    assert num_predict(requests) == [2048, OLLAMA_LONGER_REPLY] * 3


def ask_serve(
    tmp_path: Path,
    chats: list[bytes | httpx.Response],
    upstream: OllamaClient | None = None,
    **body: Any,
) -> httpx.Response:
    """What `hearth serve` answers one request, with an Ollama that sends chats,
    or the one that upstream is for."""
    upstream = upstream or client_for(replies(*chats))
    settings = Settings(
        home=tmp_path / "home", model="bonsai-2:27b", permission_mode="auto"
    )
    server = ProxyServer(
        ("127.0.0.1", 0), upstream, settings, cwd=tmp_path, context_tokens=WINDOW
    )
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    request = {"messages": [{"role": "user", "content": WRITE_LONG}], **body}
    try:
        with httpx.Client(base_url=server.url, trust_env=False, timeout=10) as http:
            return http.post("/chat/completions", json=request)
    finally:
        server.shutdown()
        server.server_close()
        upstream.close()


@pytest.mark.parametrize("error", [REPEAT_LIMIT, STOPPED_XML])
def test_serve_passes_an_error_that_names_no_call_on(
    error: str, tmp_path: Path
) -> None:
    # An editor has a loop of its own, and is told what Ollama said.
    model = {"model": "bonsai-2:27b", "tools": [WRITE]}
    response = ask_serve(tmp_path, [http_error(error)], **model)
    assert response.status_code == 502
    assert response.json()["error"] == {
        "message": f"Ollama returned HTTP 500: {error}",
        "type": "upstream_error",
    }

    # Once the reply has begun, the error ends the stream, with no [DONE].
    response = ask_serve(tmp_path, [error_after(WORDS, error)], **model, stream=True)
    assert response.status_code == 200
    events = [e.removeprefix("data: ") for e in response.text.split("\n\n") if e]
    assert json.loads(events[-1])["error"]["message"] == f"Ollama error: {error}"
    assert "[DONE]" not in events


@pytest.mark.parametrize("error", [REPEAT_LIMIT, STOPPED_XML])
def test_hearth_agent_goes_on_after_an_error_that_names_no_call(
    error: str, tmp_path: Path
) -> None:
    chats = [
        dropped(),
        http_error(error),
        lines(end(tool_calls=[SHORT_WRITE])),
        lines(message(content="It is written."), end()),
    ]
    response = ask_serve(tmp_path, chats, model="hearth-agent")
    assert response.status_code == 200
    reply = response.json()["choices"][0]["message"]["content"]
    assert reply.endswith("It is written.")
    assert (tmp_path / "long.py").exists()


# -- a card too slow for the longer reply (#402) --------------------------------


class SlowOllama:
    """An Ollama that takes its time over a file of needs tokens: reading
    seconds for the prompt, then speed tokens a second, and a little slower
    past the first ask's limit. Told to send less, it sends a short file,
    unless it is stubborn.

    Nothing waits: a request that takes longer than its timeout fails as it
    would then.
    """

    def __init__(
        self, speed: float, needs: int, reading: float = 2.0, stubborn: bool = False
    ) -> None:
        self.speed, self.needs, self.reading = speed, needs, reading
        self.stubborn = stubborn
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        last, limit = body["messages"][-1], body["options"]["num_predict"]
        if last["role"] == "tool":
            tokens, reply = 20, {"content": "It is written."}
        elif last["content"] == CUT_OFF_NUDGE and not self.stubborn:
            tokens, reply = 900, {"tool_calls": [SHORT_WRITE]}
        else:
            tokens, reply = self.needs, {"tool_calls": [LONG_WRITE]}
        written = min(tokens, limit)
        speed = self.speed * (0.85 if written > num_predict(self.requests)[0] else 1)
        if self.reading + written / speed > request.extensions["timeout"]["read"]:
            raise httpx.ReadTimeout("timed out", request=request)
        # A call past the limit is dropped: nothing of it comes.
        ending = end("length") if tokens > limit else end(**reply)
        return httpx.Response(
            200, content=lines(timed(ending, written, speed, self.reading))
        )


def timed(
    ending: dict[str, Any], tokens: int, speed: float, reading: float
) -> dict[str, Any]:
    """The line that ends a reply of so many tokens, with Ollama's times."""
    return {
        **ending,
        "eval_count": tokens,
        "eval_duration": int(tokens / speed * 1e9),
        "prompt_eval_duration": int(reading * 1e9),
    }


def slow_client(ollama: SlowOllama, **env: str) -> OllamaClient:
    """Hearth's own client for it, with the settings in env."""
    client = cli.make_client(
        "ollama",
        "http://ollama.test:11434",
        Settings.from_env(env),
        httpx.MockTransport(ollama),
    )
    assert isinstance(client, OllamaClient)
    return client


RUNS_ON = 100_000
SHORT = SHORT_WRITE["function"]["arguments"]["content"]  # type: ignore[index]


@pytest.mark.parametrize(
    ("speed", "needs", "asked", "file"),
    [
        # Before, the second ask had 16,384 in every row, and the first, the
        # third and the last ended the request at the timeout, with no file.
        (10, 8_799, [2048, 4800, 2048, 2048], SHORT),
        (20, 8_799, [2048, 9600, 2048], LONG),
        (20, RUNS_ON, [2048, 9600, 2048, 2048], SHORT),
        (56, 8_799, [2048, OLLAMA_LONGER_REPLY, 2048], LONG),
        # Ten minutes would bring 350 tokens more: told to send less at once.
        (5, 8_799, [2048, 2048, 2048], SHORT),
    ],
    ids=["10", "20", "20, runs on", "56", "5"],
)
def test_a_second_ask_has_no_more_room_than_can_be_written_in_time(
    speed: float, needs: int, asked: list[int], file: str, tmp_path: Path
) -> None:
    ollama = SlowOllama(speed, needs)
    agent = ollama_agent(tmp_path)
    agent.client = slow_client(ollama)
    agent.context_tokens = WINDOW

    reply = agent.run(WRITE_LONG)

    assert reply == "It is written."
    assert num_predict(ollama.requests) == asked
    assert (tmp_path / "long.py").read_text() == file
    told = [m["content"] for m in agent.messages if m["role"] == "user"][1:]
    assert told == ([CUT_OFF_NUDGE] if file == SHORT else [])
    assert isinstance(agent.ui, Notices)
    assert agent.ui.notices == ([asking_again(asked[1])] if asked[1] > 2048 else [])


@pytest.mark.parametrize(
    ("limit", "speed", "room"),
    [
        # 2,048 tokens more than the first ask, or there is no second one.
        (2048, 8.5, None),
        (2048, 8.6, 4_128),
        (4096, 12.7, None),
        (4096, 12.9, 6_192),
        # Of twice the limit there is less, but it is 6,208 tokens more.
        (8192, 30, 14_400),
    ],
)
def test_a_second_ask_on_a_slow_card_brings_enough_more(
    limit: int, speed: float, room: int | None, tmp_path: Path
) -> None:
    ollama = SlowOllama(speed, limit + 1_500)
    agent = ollama_agent(tmp_path)
    agent.client = slow_client(ollama)
    agent.settings.max_tokens = limit
    agent.context_tokens = WINDOW

    agent.run(WRITE_LONG)

    second = num_predict(ollama.requests)[1]
    assert second == (room or limit)
    assert (tmp_path / "long.py").read_text() == (LONG if room else SHORT)


def test_a_long_read_is_not_charged_to_the_second_ask(tmp_path: Path) -> None:
    # Ollama has the prompt in its cache by then. With 100 seconds taken off as
    # well as the margin, there were 4,000 tokens, and so no second ask.
    ollama = SlowOllama(10, 4_000, reading=100)
    agent = ollama_agent(tmp_path)
    agent.client = slow_client(ollama)
    agent.context_tokens = WINDOW

    agent.run(WRITE_LONG)

    assert num_predict(ollama.requests) == [2048, 4_800, 2048]
    assert (tmp_path / "long.py").read_text() == LONG


@pytest.mark.parametrize(
    ("speed", "window", "note"),
    [
        (5, WINDOW, TOO_SLOW_NOTE.format(seconds=600)),
        (10, WINDOW, TOO_SLOW_NOTE.format(seconds=600)),
        (56, WINDOW, CUT_OFF_NOTE),
        # It is the window that has no room, as Hearth counts a short one.
        (20, 4_096, CUT_OFF_NOTE),
    ],
)
def test_the_last_note_names_the_setting_that_helps(
    speed: float, window: int, note: str, tmp_path: Path
) -> None:
    # A higher HEARTH_MAX_TOKENS had the first ask itself time out at 5 a second.
    agent = ollama_agent(tmp_path)
    agent.client = slow_client(SlowOllama(speed, RUNS_ON, stubborn=True))
    agent.context_tokens = window

    reply = agent.run(WRITE_LONG)

    assert reply == note
    assert ("HEARTH_REQUEST_TIMEOUT" in reply) == (window == WINDOW and speed < 56)
    assert "600 seconds" in TOO_SLOW_NOTE.format(seconds=600.0)


def test_a_longer_timeout_gives_a_slow_card_more_room(tmp_path: Path) -> None:
    ollama = SlowOllama(10, 8_799)
    agent = ollama_agent(tmp_path)
    agent.client = slow_client(ollama, HEARTH_REQUEST_TIMEOUT="1800")
    agent.context_tokens = WINDOW

    agent.run(WRITE_LONG)

    assert num_predict(ollama.requests) == [2048, 14_400, 2048]
    assert (tmp_path / "long.py").read_text() == LONG


def test_hearth_agent_works_out_the_room_from_the_speed_too(tmp_path: Path) -> None:
    ollama = SlowOllama(10, 8_799)

    response = ask_serve(tmp_path, [], slow_client(ollama), model="hearth-agent")

    assert num_predict(ollama.requests) == [2048, 4800, 2048, 2048]
    reply = response.json()["choices"][0]["message"]["content"]
    assert reply.endswith("It is written.")


READ_IT = {"function": {"name": "read_file", "arguments": {"path": "notes.txt"}}}


@pytest.mark.parametrize(
    ("earlier", "room"),
    [
        # 600 x 0.8 x 10.
        ([(300, 10)], 4_800),
        # The latest counts.
        ([(300, 30), (300, 10)], 4_800),
        # Not one of a few tokens, whose speed can be far off.
        ([(300, 10), (LEAST_MEASURED - 1, 100)], 4_800),
        ([(LEAST_MEASURED - 1, 10)], OLLAMA_LONGER_REPLY),
        ([(LEAST_MEASURED, 10)], 4_800),
    ],
)
def test_after_an_error_the_speed_is_that_of_an_earlier_reply(
    earlier: list[tuple[int, float]], room: int, tmp_path: Path
) -> None:
    # Ollama's error for a cut-off call has no count and no time.
    (tmp_path / "notes.txt").write_text("thirty functions\n")
    requests: list[httpx.Request] = []
    agent = ollama_agent(
        tmp_path,
        *[lines(timed(end(tool_calls=[READ_IT]), *reply, 10)) for reply in earlier],
        cut_error(),
        lines(end(tool_calls=[LONG_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW

    agent.run(WRITE_LONG)

    assert num_predict(requests)[len(earlier) :] == [2048, room, 2048]


def test_the_window_still_limits_a_second_ask_on_a_slow_card(tmp_path: Path) -> None:
    # 36,416 - 30,000 - 256, where 9,600 could be written in time.
    requests: list[httpx.Request] = []
    cut = {**timed(end("length"), 2048, 20, 2), "prompt_eval_count": 30_000}
    agent = ollama_agent(
        tmp_path,
        lines(cut),
        lines(end(tool_calls=[LONG_WRITE])),
        lines(message(content="It is written."), end()),
        requests=requests,
    )
    agent.context_tokens = WINDOW

    agent.run(WRITE_LONG)

    assert num_predict(requests) == [2048, 6_160, 2048]


def test_a_models_speed_is_not_taken_for_anothers() -> None:
    reply = lines(timed(end(), 300, 10, 10))
    client = client_for(fake_ollama(reply))
    hi = [{"role": "user", "content": "hi"}]
    assert client.writable_in_time("gpt-oss:20b") is None
    client.chat(hi, model="gpt-oss:20b")
    assert client.writable_in_time("gpt-oss:20b") == 4_800
    assert client.writable_in_time("bonsai-2:27b") is None

    # /model loads the other one, which can move this one to the CPU.
    client.load("bonsai-2:27b", WINDOW)
    assert client.writable_in_time("gpt-oss:20b") is None


@pytest.mark.parametrize(("reading", "room"), [(120, 4_800), (200, 4_000), (700, 0)])
def test_a_prompt_that_takes_most_of_the_time_leaves_less_to_write(
    reading: float, room: int
) -> None:
    client = client_for(fake_ollama(lines(timed(end(), 300, 10, reading))))
    client.chat([{"role": "user", "content": "hi"}], model="gpt-oss:20b")
    assert client.writable_in_time("gpt-oss:20b") == room


def test_a_speed_from_before_ollama_loaded_the_model_again_is_forgotten() -> None:
    # It can have had less of the video memory then, as beside a game.
    slow, call = timed(end(), 300, 6, 1), timed(end(), 25, 60, 1)
    chats = [
        slow,
        {**call, "load_duration": 90_000_000},
        {**call, "load_duration": 9 * 10**9},
    ]
    client = client_for(
        replies(*map(lines, [*chats, {**slow, "load_duration": 9 * 10**9}]))
    )
    rooms = []
    for _ in range(4):
        client.chat([{"role": "user", "content": "hi"}], model="gpt-oss:20b")
        rooms.append(client.writable_in_time("gpt-oss:20b"))
    assert rooms == [2_880, 2_880, None, 2_880]


@pytest.mark.parametrize("odd", ["30s", float("nan"), float("inf"), [1], -5, 0, None])
def test_a_time_that_is_no_number_does_not_lose_the_reply(odd: Any) -> None:
    times = dict.fromkeys(
        ("eval_duration", "prompt_eval_duration", "load_duration"), odd
    )
    client = client_for(fake_ollama(lines(message(content="Hi."), {**end(), **times})))
    reply = client.chat([{"role": "user", "content": "hi"}], model="gpt-oss:20b")
    assert reply.content == "Hi."
    assert client.writable_in_time("gpt-oss:20b") is None


@pytest.mark.parametrize("backend", ["ollama", "lemonade"])
def test_every_request_waits_as_long_as_the_setting_says(
    backend: str, tmp_path: Path
) -> None:
    waits: list[tuple[str, dict[str, float]]] = []
    fake = fake_ollama() if backend == "ollama" else fake_lemonade()

    def handler(request: httpx.Request) -> httpx.Response:
        waits.append((request.url.path, request.extensions["timeout"]))
        return fake.handle_request(request)

    env = {"HEARTH_REQUEST_TIMEOUT": "1234.5", "HEARTH_HOME": str(tmp_path)}
    settings = Settings.from_env({**env, "HEARTH_BACKEND": backend})
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    image = {"name": "shot.png", "type": "image/png", "data": "AAAA"}
    with cli.connect(settings, httpx.MockTransport(handler)) as client:
        cli.load_or_warn(client, settings, ui)
        client.list_models()
        client.chat([{"role": "user", "content": "hi"}], model=settings.model)
        read_apart(client, settings, settings.model, image, "What is it?", str)

    asked = [path for path, _ in waits]
    assert len([path for path in asked if "/chat" in path]) == 2
    assert any(path.endswith(("/load", "/api/generate")) for path in asked)
    assert {(wait["read"], wait["connect"]) for _, wait in waits} == {(1234.5, 5)}


TIMED_OUT = (
    "timed out after 0.2 seconds with nothing from the server. To wait longer, set "
    "HEARTH_REQUEST_TIMEOUT to more seconds."
)


@pytest.fixture
def silent() -> Iterator[OllamaClient]:
    """A client for a server that takes requests and never answers them."""
    settings = Settings.from_env({"HEARTH_REQUEST_TIMEOUT": "0.2"})
    with socket.create_server(("127.0.0.1", 0)) as server:
        url = f"http://127.0.0.1:{server.getsockname()[1]}"
        client = cli.make_client("ollama", url, settings)
        assert isinstance(client, OllamaClient)
        with client:
            yield client


def test_the_terminal_says_how_long_it_waited(
    silent: OllamaClient, tmp_path: Path
) -> None:
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    agent = ollama_agent(tmp_path)
    agent.client, agent.ui = silent, ui

    cli.run_turn(agent, WRITE_LONG, ui)
    cli.load_or_warn(silent, agent.settings, ui)

    shown = ui.out.getvalue()  # type: ignore[attr-defined]
    assert f"Lost connection to Ollama: {TIMED_OUT}" in shown
    assert f"Cannot reach Ollama at {silent.base_url}: {TIMED_OUT}" in shown


@pytest.mark.parametrize(
    "body",
    [
        {"model": "bonsai-2:27b"},
        {"model": "bonsai-2:27b", "stream": True},
        {"model": "hearth-agent"},
    ],
    ids=["model", "model, streamed", "hearth-agent"],
)
def test_vs_code_is_told_how_long_hearth_waited(
    body: dict[str, Any], silent: OllamaClient, tmp_path: Path
) -> None:
    response = ask_serve(tmp_path, [], silent, **body)
    assert response.status_code == 502
    message = response.json()["error"]["message"]
    assert message == f"Lost connection to Ollama: {TIMED_OUT}"


def test_a_request_the_server_does_not_take_in_time_names_the_setting_too() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.WriteTimeout("timed out", request=request)

    with pytest.raises(
        ServerError, match=r"timed out after 600 seconds with .*_TIMEOUT"
    ):
        client_for(httpx.MockTransport(handler)).health()


def test_a_server_that_cannot_be_reached_is_not_about_the_setting() -> None:
    # Connecting has 5 seconds, whatever the setting says.
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    with pytest.raises(ServerError) as error:
        client_for(httpx.MockTransport(handler)).health()
    assert str(error.value).endswith("ollama.test:11434: timed out")


# -- keeping the model loaded (#110) -------------------------------------------


def test_chat_and_load_send_keep_alive() -> None:
    requests: list[httpx.Request] = []
    client = client_for(fake_ollama(requests=requests), keep_alive="30m")
    client.load("gpt-oss:20b", 20096)
    client.chat([{"role": "user", "content": "hi"}], model="gpt-oss:20b")
    assert sent(requests, "/api/generate")["keep_alive"] == "30m"
    assert sent(requests, "/api/chat")["keep_alive"] == "30m"


@pytest.mark.parametrize(
    ("value", "expected"),
    [("30m", "30m"), ("1h30m", "1h30m"), (" 2H ", "2h"), ("-1", -1),
     ("3600", 3600), ("0", 0), ("default", None)],
)  # fmt: skip
def test_keep_alive_setting(value: str, expected: str | int | None) -> None:
    assert parse_keep_alive(value) == expected
    assert Settings.from_env({"HEARTH_KEEP_ALIVE": value}).keep_alive == expected


@pytest.mark.parametrize("value", ["forever", "30 minutes", "m", "1d"])
def test_a_bad_keep_alive_names_the_setting(value: str) -> None:
    with pytest.raises(ValueError, match="HEARTH_KEEP_ALIVE"):
        parse_keep_alive(value)


def test_hearth_keeps_the_model_loaded_for_30_minutes(settings: Settings) -> None:
    client = cli.make_client("ollama", "http://localhost:11434", settings)
    assert isinstance(client, OllamaClient) and client.keep_alive == "30m"


# -- a model partly on the CPU (#109) ------------------------------------------

GIB = 2**30


def test_doctor_warns_when_part_of_the_model_is_on_the_cpu(
    settings: Settings,
) -> None:
    settings.backend, settings.base_url = "ollama", "http://localhost:11434"
    settings.model = "gpt-oss:20b"  # the model the fake Ollama serves
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    split = (int(11.9 * GIB), int(10.6 * GIB))  # measured at a 131,072 window
    assert cli.doctor(settings, ui, fake_ollama(memory=split)) == 0  # still works
    out = ui.out.getvalue()  # type: ignore[attr-defined]
    assert "1.3 GiB of gpt-oss:20b's 11.9 GiB runs on the CPU" in out
    assert "HEARTH_CONTEXT_BUDGET (now 32,000)" in out  # Ollama's default


@pytest.mark.parametrize(
    "memory", [None, (int(11.9 * GIB), int(11.9 * GIB))], ids=["unknown", "all-gpu"]
)
def test_doctor_is_quiet_when_the_model_fits(
    settings: Settings, memory: tuple[int, int] | None
) -> None:
    settings.backend, settings.base_url = "ollama", "http://localhost:11434"
    settings.model = "gpt-oss:20b"  # the model the fake Ollama serves
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    assert cli.doctor(settings, ui, fake_ollama(memory=memory)) == 0
    assert "CPU" not in ui.out.getvalue()  # type: ignore[attr-defined]


def test_start_up_says_when_the_model_runs_wholly_on_the_cpu(
    settings: Settings,
) -> None:
    settings.model = "gpt-oss:20b"
    client = client_for(fake_ollama(memory=(int(11.9 * GIB), 0)))
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    cli.load_or_warn(client, settings, ui)
    out = ui.out.getvalue()  # type: ignore[attr-defined]
    assert "gpt-oss:20b runs wholly on the CPU" in out
