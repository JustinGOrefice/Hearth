"""Tests for `hearth serve`, replaying streams shaped like real NPU output."""

import _thread
import base64
import concurrent.futures
import contextlib
import http.client
import io
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from hearth import cli, images, reminders
from hearth.agent import (
    CUT_OFF_ANSWER_NOTE,
    LOOP_NOTE,
    MAX_NUDGES,
    THINKING_NOTE,
    Agent,
    AgentUI,
    context_window,
    over_limit_notice,
    schema_tokens,
)
from hearth.config import Settings
from hearth.llm import LemonadeClient, ToolCall
from hearth.mcp_tools import McpTool
from hearth.permissions import (
    NO_WAY_TO_ASK,
    OUTSIDE_NO_WAY_TO_ASK,
    READ_ONLY_REFUSAL,
    PermissionPolicy,
)
from hearth.serve import (
    OUTSIDE_NOTE,
    READ_ONLY_NOTE,
    BadRequest,
    ProxyServer,
    Readings,
    Sessions,
    Transcript,
    _code,
    agent_turns,
    chat_arguments,
    conversation_key,
    from_browser,
    is_local_name,
    numbered_after,
    plain_message,
    rejoined,
    turn_text,
    without_editor_notes,
)
from hearth.tools import CUT_SHORT, WHERE_IT_SHOWS

from .test_assistant_cli import fake_lemonade, uninterrupted
from .test_images import jpeg, png, webp
from .test_mcp import EMAIL, FakeBridge, Host, mcp_tool
from .test_ollama import fake_ollama

Handler = Callable[[httpx.Request], httpx.Response]


def sse(*chunks: dict | str) -> bytes:
    lines = []
    for chunk in chunks:
        payload = chunk if isinstance(chunk, str) else json.dumps(chunk)
        lines.append(f"data: {payload}\n\n")
    return "".join(lines).encode()


def delta(finish_reason=None, **fields) -> dict:
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish_reason}]}


# The shape Lemonade's NPU backend streams for Qwen3-4B: the raw tag text as
# content, "stop" before the structured call, the id "-" and a repeated tag.
NPU_TOOL_STREAM = sse(
    delta(content="Let me look.\n<tool_call>"),
    delta(content='\n{"name": "bash", "arguments": {"command": "ls /tmp"}}\n'),
    delta(content="</tool_call>"),
    delta(content="</tool_call>", finish_reason="stop"),
    delta(
        tool_calls=[
            {
                "index": 0,
                "id": "-",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"command":"ls /tmp"}'},
            }
        ]
    ),
    {
        "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
        "usage": {"prompt_tokens": 154, "completion_tokens": 21},
    },
    "[DONE]",
)

# Qwen3.5-4B: thinking as content up to </think>, then an XML-style call that
# Lemonade never turns into a structured one.
QWEN35_TOOL_STREAM = sse(
    delta(content="I should use glob to find the files.\n</think>\n\n"),
    delta(content="<tool_call>\n<function=glob>\n<parameter=pattern>\n"),
    delta(
        content="tests/test_*.py\n</parameter>\n</function>\n</tool_call>\n",
        finish_reason="stop",
    ),
    "[DONE]",
)

QWEN35_ANSWER_STREAM = sse(
    delta(content="The port is in config.toml.\n</th"),
    delta(content="ink>\n\nIt listens"),
    delta(content=" on 8417"),
    delta(content="..", finish_reason="stop"),  # the NPU repeats the last token
    "[DONE]",
)


def lemonade(
    chat: bytes | Handler = b"",
    seen: list[dict] | None = None,
    models: Handler | None = None,
) -> Handler:
    """A stand-in for Lemonade that answers chat requests with one stream.
    models: answers for its list of models, which has the NPU's alone."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/health"):
            return httpx.Response(200, json={"status": "ok", "version": "2026.49.0"})
        if path.endswith("/models"):
            if models is not None:
                return models(request)
            return httpx.Response(
                200, json={"object": "list", "data": [{"id": "Qwen3.5-4B-NPU"}]}
            )
        if "/models/" in path:
            return httpx.Response(200, json={"max_context_window": 16384})
        if seen is not None:
            seen.append(json.loads(request.content))
        if callable(chat):
            return chat(request)
        return httpx.Response(200, content=chat)

    return handler


@pytest.fixture
def serve() -> Iterator[Callable[..., httpx.Client]]:
    """Start a proxy in front of a fake Lemonade; returns a client for it."""
    cleanup: list[Callable[[], None]] = []

    def start(
        handler: Handler,
        log: list[str] | None = None,
        settings: Settings | None = None,
        cwd: Path | None = None,
        client_address: str | None = None,
        mcp: Any = None,
    ) -> httpx.Client:
        upstream = LemonadeClient(
            "http://lemonade.test/v1", transport=httpx.MockTransport(handler)
        )
        server = ProxyServer(
            ("127.0.0.1", 0),
            upstream,
            settings or Settings(base_url="http://lemonade.test/v1"),
            log=log.append if log is not None else None,
            cwd=cwd,
            mcp=mcp,
        )
        if client_address:
            # As if the request had come from another computer.
            accept = server.get_request
            server.get_request = lambda: (accept()[0], (client_address, 50000))  # type: ignore[method-assign]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        client = httpx.Client(base_url=server.url, trust_env=False, timeout=10)
        cleanup.extend(
            [client.close, server.shutdown, server.server_close, upstream.close]
        )
        return client

    yield start
    for step in cleanup:
        step()


def events(response: httpx.Response) -> list[Any]:
    """The payloads of a server-sent event stream, parsed except for [DONE]."""
    assert response.headers["content-type"] == "text/event-stream"
    payloads = [
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    return [p if p == "[DONE]" else json.loads(p) for p in payloads]


def deltas(chunks: list[Any], field: str) -> list[Any]:
    return [
        choice["delta"][field]
        for chunk in chunks
        if isinstance(chunk, dict)
        for choice in chunk["choices"]
        if field in choice["delta"]
    ]


def ask(
    client: httpx.Client, headers: dict[str, str] | None = None, **fields: Any
) -> httpx.Response:
    body = {"model": "Qwen3-4B-Instruct-2507-NPU", "messages": [{"role": "user"}]}
    body["messages"][0]["content"] = "hi"  # type: ignore[index]
    return client.post("/chat/completions", json={**body, **fields}, headers=headers)


def wait_for(condition: Callable[[], Any], seconds: float = 5) -> bool:
    """Wait for something the server does in its own time; False if it never does."""
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


# -- streaming ----------------------------------------------------------------------


def test_npu_tool_call_becomes_a_standard_streamed_call(serve) -> None:
    log: list[str] = []
    client = serve(lemonade(NPU_TOOL_STREAM), log)

    chunks = events(ask(client, stream=True, stream_options={"include_usage": True}))

    assert chunks[-1] == "[DONE]"
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[0]["object"] == "chat.completion.chunk"
    assert len({chunk["id"] for chunk in chunks[:-1]}) == 1
    # The raw tag text never reaches the editor.
    assert "".join(deltas(chunks, "content")) == "Let me look.\n"
    ((call,),) = deltas(chunks, "tool_calls")
    assert call["index"] == 0 and call["type"] == "function"
    assert call["id"].startswith("call_")
    assert call["function"] == {"name": "bash", "arguments": '{"command":"ls /tmp"}'}
    finishes = [c["choices"][0]["finish_reason"] for c in chunks[:-2]]
    assert finishes[-1] == "tool_calls" and set(finishes[:-1]) == {None}
    assert chunks[-2] == {
        **{k: chunks[0][k] for k in ("id", "object", "created", "model")},
        "choices": [],
        "usage": {"prompt_tokens": 154, "completion_tokens": 21, "total_tokens": 175},
    }
    assert any("154 in / 21 out tokens, 1 tool call" in line for line in log)


def test_usage_is_only_streamed_when_asked_for(serve) -> None:
    chunks = events(ask(serve(lemonade(NPU_TOOL_STREAM)), stream=True))
    assert all("usage" not in chunk for chunk in chunks[:-1])


def test_qwen35_text_only_call_and_thinking(serve) -> None:
    chunks = events(
        ask(serve(lemonade(QWEN35_TOOL_STREAM)), model="Qwen3.5-4B-NPU", stream=True)
    )

    assert "".join(deltas(chunks, "reasoning_content")) == (
        "I should use glob to find the files.\n"
    )
    assert deltas(chunks, "content") == []
    ((call,),) = deltas(chunks, "tool_calls")
    assert call["function"]["name"] == "glob"
    assert json.loads(call["function"]["arguments"]) == {"pattern": "tests/test_*.py"}
    assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_qwen35_answer_streams_without_thinking_or_the_repeated_token(serve) -> None:
    chunks = events(
        ask(serve(lemonade(QWEN35_ANSWER_STREAM)), model="Qwen3.5-4B-NPU", stream=True)
    )

    assert "".join(deltas(chunks, "reasoning_content")) == (
        "The port is in config.toml.\n"
    )
    # No </think>, no blank lines before the answer, and one full stop.
    assert deltas(chunks, "content") == ["It listens", " on 8417", "."]
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"


def test_thinking_that_never_closes_is_sent_as_the_reply(serve) -> None:
    derailed = sse(
        delta(content="Now I'll rename it using edit_file."),
        delta(content="\nuser\n\nuser\nuser", finish_reason="stop"),
    )
    chunks = events(ask(serve(lemonade(derailed)), model="Qwen3.5-4B-NPU", stream=True))
    assert "".join(deltas(chunks, "reasoning_content")).startswith("Now I'll rename")
    # The editor would otherwise get a reply with no text at all.
    assert deltas(chunks, "content") == ["Now I'll rename it using edit_file."]
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"


def test_a_looping_reply_ends_as_cut_off(serve) -> None:
    looping = sse(delta(content="Now I need to update api.py."), *[
        delta(content="\nuser\n") for _ in range(400)
    ])  # fmt: skip
    chunks = events(ask(serve(lemonade(looping)), stream=True))
    assert chunks[-2]["choices"][0]["finish_reason"] == "length"
    assert len("".join(deltas(chunks, "content"))) < 1500


@pytest.mark.parametrize("stream", [True, False])
def test_a_call_cut_off_by_the_token_limit_is_not_passed_on(serve, stream) -> None:
    # The editor would run it, and write the first part of a file over all of it.
    cut_off = sse(
        delta(content="<tool_call>\n<function=create_file>\n<parameter=path>\nbig.py"),
        delta(content="\n</parameter>\n<parameter=content>\ndef a():\n    retu"),
        delta(finish_reason="length"),
        "[DONE]",
    )
    tool = {"type": "function", "function": {"name": "create_file"}}
    response = ask(
        serve(lemonade(cut_off)), model="Qwen3.5-4B-NPU", stream=stream, tools=[tool]
    )
    if stream:
        chunks = events(response)
        assert deltas(chunks, "tool_calls") == deltas(chunks, "content") == []
        assert chunks[-2]["choices"][0]["finish_reason"] == "length"
    else:
        (choice,) = response.json()["choices"]
        assert choice["message"] == {"role": "assistant", "content": ""}
        assert choice["finish_reason"] == "length"


RUN_TESTS = {
    "type": "function",
    "function": {
        "name": "run_tests",
        "parameters": {
            "type": "object",
            "properties": {"filter": {"type": "string"}, "watch": {"type": "boolean"}},
        },
    },
}
AS_PYTHON = '<tool_call>run_tests("unit")</tool_call>'
WITH_A_LIST = '<tool_call>{"name": "run_tests", "arguments": ["unit"]}</tool_call>'
BROKEN_JSON = '<tool_call>{"name": "run_tests", "arguments": {"a" 1}}</tool_call>'
# A call with a parameter that run_tests lacks, and the note the editor gets.
UNREAD_CALL = (
    "<tool_call>\n<function=run_tests>\n<parameter=verbose>\ntrue\n</parameter>\n"
    "</function>\n</tool_call>"
)
UNREAD_NOTE = (
    "(The call to `run_tests` was not run, as Hearth could not read it: `a "
    "parameter has a name run_tests does not have (verbose): its parameters are "
    "filter, watch`.)"
)


def structured_call(arguments: str) -> dict:
    function = {"name": "run_tests", "arguments": arguments}
    return delta(tool_calls=[{"index": 0, "id": "-", "function": function}])


def sent(response: httpx.Response, stream: bool) -> tuple[str, list[dict], str]:
    """A reply's text, the calls in it and its finish_reason."""
    if stream:
        chunks = events(response)
        calls = [call for part in deltas(chunks, "tool_calls") for call in part]
        finish = chunks[-2]["choices"][0]["finish_reason"]
        return "".join(deltas(chunks, "content")), calls, finish
    (choice,) = response.json()["choices"]
    message = choice["message"]
    return message["content"], message.get("tool_calls", []), choice["finish_reason"]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    ("call", "finish", "reason"),
    [
        (delta(content=UNREAD_CALL), "stop", "does not have (verbose)"),
        (delta(content=AS_PYTHON), "stop", "written as a Python call"),
        (delta(content=WITH_A_LIST), "stop", "arguments must be a JSON object"),
        (delta(content=BROKEN_JSON), "stop", "the tool call is not valid JSON"),
        (structured_call('{"a" 1}'), "tool_calls", "arguments are not valid JSON"),
    ],
)
def test_a_call_that_could_not_be_read_is_not_passed_on(
    serve, call: dict, finish: str, reason: str, stream: bool
) -> None:
    # The editor got it with no arguments, or with text that VS Code takes as
    # none, and ran it with its defaults (#504).
    client = serve(lemonade(sse(call, delta(finish_reason=finish), "[DONE]")))
    text, calls, finished = sent(ask(client, stream=stream, tools=[RUN_TESTS]), stream)
    assert calls == [] and finished == "stop"
    assert text.startswith("(The call to `run_tests` was not run") and reason in text


@pytest.mark.parametrize("stream", [True, False])
def test_a_call_beside_one_that_could_not_be_read_is_passed_on(serve, stream) -> None:
    # As Hearth's own agent runs it; the notes tell the model of the others.
    good = '<tool_call>{"name": "run_tests", "arguments": {"watch": true}}</tool_call>'
    three = sse(
        delta(content=f"I'll run all.{UNREAD_CALL}{good}{UNREAD_CALL}"),
        delta(finish_reason="stop"),
        "[DONE]",
    )
    response = ask(serve(lemonade(three)), stream=stream, tools=[RUN_TESTS])
    text, (call,), finish = sent(response, stream)
    assert text == f"I'll run all.\n\n{UNREAD_NOTE}\n\n{UNREAD_NOTE}"
    assert call["function"] == {"name": "run_tests", "arguments": '{"watch": true}'}
    assert finish == "tool_calls"
    if stream:  # the call comes last, before the finish_reason and [DONE]
        assert "tool_calls" in events(response)[-3]["choices"][0]["delta"]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("arguments", ["null", " "])
def test_a_call_with_null_for_its_arguments_is_passed_on(
    serve, arguments: str, stream: bool
) -> None:
    reply = sse(structured_call(arguments), delta(finish_reason="tool_calls"), "[DONE]")
    response = ask(serve(lemonade(reply)), stream=stream, tools=[RUN_TESTS])
    text, (call,), finish = sent(response, stream)
    assert call["function"] == {"name": "run_tests", "arguments": arguments}
    assert not text and finish == "tool_calls"


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    ("finish", "note"),
    [
        (
            "stop",
            "(Hearth could not read this as a tool call, so nothing was run: `all()`.)",
        ),
        ("length", ""),
    ],
)
def test_a_tool_call_block_without_a_call_gets_a_note(
    serve, finish: str, note: str, stream: bool
) -> None:
    # The reply was empty, and ended with "stop".
    block = delta(content="<tool_call>all()</tool_call>")
    client = serve(lemonade(sse(block, delta(finish_reason=finish), "[DONE]")))
    response = ask(client, stream=stream, tools=[RUN_TESTS])
    assert sent(response, stream) == (note, [], finish)


def test_the_note_on_a_call_follows_thinking_that_never_closes(serve) -> None:
    derailed = sse(
        delta(content=f"I'll run the tests.{UNREAD_CALL}"),
        delta(finish_reason="stop"),
        "[DONE]",
    )
    client = serve(lemonade(derailed))
    response = ask(client, model="Qwen3.5-4B-NPU", stream=True, tools=[RUN_TESTS])
    assert sent(response, True) == (f"I'll run the tests.\n\n{UNREAD_NOTE}", [], "stop")


@pytest.mark.parametrize("stream", [True, False])
def test_an_example_of_a_harmony_call_is_not_passed_on_as_one(serve, stream) -> None:
    # The editor got a call of bash, and a reply without the text (#492).
    text = (
        "gpt-oss runs a command so:\n\n<|channel|>commentary to=functions.bash "
        '<|constrain|>json<|message|>{"command": "rm -rf build"}<|call|>'
    )
    explained = sse(
        delta(content=text[:40]), delta(content=text[40:], finish_reason="stop")
    )
    response = ask(serve(lemonade(explained)), stream=stream)
    if stream:
        chunks = events(response)
        assert deltas(chunks, "tool_calls") == []
        assert "".join(deltas(chunks, "content")) == text
        assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    else:
        (choice,) = response.json()["choices"]
        assert choice["message"] == {"role": "assistant", "content": text}
        assert choice["finish_reason"] == "stop"


# -- whole replies ------------------------------------------------------------------


def test_reply_without_streaming(serve) -> None:
    client = serve(lemonade(QWEN35_TOOL_STREAM))

    body = ask(client, model="Qwen3.5-4B-NPU").json()

    assert body["object"] == "chat.completion" and body["model"] == "Qwen3.5-4B-NPU"
    (choice,) = body["choices"]
    assert choice["finish_reason"] == "tool_calls"
    message = choice["message"]
    assert message["role"] == "assistant" and message["content"] is None
    assert message["reasoning_content"] == "I should use glob to find the files."
    assert message["tool_calls"][0]["function"]["name"] == "glob"
    assert "usage" not in body  # this stream reported none

    answer = ask(serve(lemonade(QWEN35_ANSWER_STREAM)), model="Qwen3.5-4B-NPU").json()
    assert answer["choices"][0]["message"]["content"] == "It listens on 8417."
    assert answer["choices"][0]["finish_reason"] == "stop"


class SlowLog(list[str]):
    """A log that takes a moment to write each line."""

    def append(self, line: str) -> None:
        time.sleep(0.05)
        super().append(line)


@pytest.mark.parametrize("stream", [True, False])
def test_a_reply_is_logged_before_its_last_bytes_are_sent(serve, stream: bool) -> None:
    # A client that has the whole reply can rely on the request being over.
    # A line written after the reply's end would not be in this log yet.
    log = SlowLog()
    client = serve(lemonade(NPU_TOOL_STREAM), log)

    assert ask(client, stream=stream).status_code == 200

    assert any("154 in / 21 out tokens, 1 tool call" in line for line in log)


def test_models_are_listed_under_any_version_prefix(serve) -> None:
    client = serve(lemonade())
    agent = {"id": "hearth-agent", "object": "model", "owned_by": "hearth"}
    expected = {"object": "list", "data": [{"id": "Qwen3.5-4B-NPU"}, agent]}
    assert client.get("/models").json() == expected
    root = str(client.base_url).removesuffix("/v1/")
    assert client.get(f"{root}/api/v1/models/").json() == expected
    assert client.get(f"{root}/models").json() == expected


# -- what Lemonade is sent ----------------------------------------------------------


def test_request_is_sent_the_way_hearth_sends_its_own(serve) -> None:
    seen: list[dict] = []
    client = serve(lemonade(sse(delta(content="ok"), "[DONE]"), seen))
    tool = {"type": "function", "function": {"name": "glob", "parameters": {}}}

    response = client.post(
        "/chat/completions",
        json={
            "model": "Qwen3.5-4B-NPU",
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are an assistant."},
                        {"type": "text", "text": "Be brief."},
                    ],
                },
                {"role": "user", "content": "list the tests"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "glob", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "a.py"},
            ],
            "tools": [tool],
            "max_completion_tokens": 512,
            "temperature": 0.2,
            "top_p": 0.9,
            "stop": ["\n\n"],
            "tool_choice": "auto",
            "n": 1,
            "parallel_tool_calls": True,
            "stream_options": {"include_usage": True},
            "user": "someone",
        },
    )

    assert response.status_code == 200
    (sent,) = seen
    assert sent["messages"][0]["content"] == "You are an assistant.\nBe brief."
    assert sent["messages"][2]["content"] == ""
    assert sent["messages"][2]["tool_calls"][0]["id"] == "call_1"
    del sent["messages"]
    assert sent == {
        "model": "Qwen3.5-4B-NPU",
        "tools": [tool],
        "max_tokens": 512,
        "temperature": 0.2,
        "top_p": 0.9,
        "stop": ["\n\n"],
        "tool_choice": "auto",
        "stream": True,  # always, so that the stream can be cleaned up
    }


def test_request_defaults_come_from_the_settings() -> None:
    settings = Settings(model="gpt-oss-20b-NPU", max_tokens=1024, temperature=0.0)
    arguments = chat_arguments(
        {"messages": [{"role": "user", "content": "x"}]}, settings
    )
    assert arguments["model"] == "gpt-oss-20b-NPU"
    assert (arguments["max_tokens"], arguments["temperature"]) == (1024, 0.0)
    assert arguments["tools"] is None and arguments["options"] == {}
    assert arguments["repair_final_chunk"] is True

    other = chat_arguments(
        {"model": "Qwen3-0.6B-GGUF", "messages": [{"role": "user"}], "tools": []},
        settings,
    )
    assert other["repair_final_chunk"] is False and other["tools"] is None


def test_plain_message_keeps_what_is_not_only_text() -> None:
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    mixed = {"role": "user", "content": [{"type": "text", "text": "what?"}, image]}
    assert plain_message(mixed) is mixed
    text = {"role": "user", "content": "hello"}
    assert plain_message(text) is text


@pytest.mark.parametrize(
    "body",
    [
        [],
        {"messages": []},
        {"messages": "hi"},
        {"messages": ["hi"]},
        {"messages": [{"content": "no role"}]},
        {"model": 4, "messages": [{"role": "user", "content": "x"}]},
    ],
)
def test_malformed_requests_are_refused(body: Any) -> None:
    with pytest.raises(BadRequest):
        chat_arguments(body, Settings())


# -- errors -------------------------------------------------------------------------


def test_bad_requests_get_an_openai_style_error(serve) -> None:
    client = serve(lemonade())
    # One connection for all of them: each answer must leave it usable.
    editor = http.client.HTTPConnection(client.base_url.host, client.base_url.port)

    def send(method: str, path: str, body: bytes | None = None) -> tuple[int, Any]:
        editor.request(method, path, body)
        response = editor.getresponse()
        return response.status, json.loads(response.read())

    status, answer = send("POST", "/v1/chat/completions", b"{nope")
    assert status == 400 and answer["error"]["type"] == "invalid_request_error"
    status, answer = send("POST", "/v1/chat/completions", b'{"model": "m"}')
    assert status == 400 and "messages" in answer["error"]["message"]
    status, answer = send("POST", "/v1/embeddings", b'{"input": "x"}')
    assert status == 404 and answer["error"]["type"] == "not_found"
    status, answer = send("GET", "/v1/nothing")
    assert status == 404 and answer["error"]["type"] == "not_found"
    status, answer = send("GET", "/v1/models")
    assert status == 200 and answer["data"]
    editor.close()


def test_a_body_of_unknown_length_closes_the_connection(serve) -> None:
    client = serve(lemonade())
    host, port = client.base_url.host, client.base_url.port
    assert port is not None
    with socket.create_connection((host, port)) as editor:
        editor.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
            b'1d\r\n{"messages": [{"role": "u"}]}\r\n0\r\n\r\n'
        )
        editor.settimeout(5)
        received = b""
        while chunk := editor.recv(4096):  # until the server closes
            received += chunk
    # One answer, and the unread body is not taken for a second request.
    assert received.count(b"HTTP/1.1") == 1
    assert received.startswith(b"HTTP/1.1 400") and b"Content-Length" in received


def test_lemonade_errors_are_passed_on(serve) -> None:
    def missing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "model nope not found"}})

    for stream in (False, True):
        response = ask(serve(lemonade(missing)), stream=stream)
        assert response.status_code == 502
        error = response.json()["error"]
        assert error["type"] == "upstream_error"
        assert "HTTP 404" in error["message"] and "nope not found" in error["message"]

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    assert serve(unreachable).get("/models").status_code == 502


def test_a_bug_is_reported_and_not_left_hanging(serve) -> None:
    def crash(request: httpx.Request) -> httpx.Response:
        raise RuntimeError("unexpected")

    log: list[str] = []
    client = serve(lemonade(crash), log)
    for stream in (False, True):
        response = ask(client, stream=stream)
        assert response.status_code == 500
        assert response.json()["error"] == {
            "message": "RuntimeError: unexpected",
            "type": "server_error",
        }
    assert log.count("  RuntimeError: unexpected") == 2
    assert client.get("/models").status_code == 200


def test_control_characters_stay_out_of_the_log(serve) -> None:
    log: list[str] = []
    client = serve(lemonade(), log)
    host, port = client.base_url.host, client.base_url.port
    assert port is not None
    with socket.create_connection((host, port)) as editor:
        editor.sendall(b"GET /v1/nope\x1b[31m HTTP/1.1\r\nHost: localhost\r\n\r\n")
        assert editor.recv(4096).startswith(b"HTTP/1.1 404")
    (line,) = log
    assert "/v1/nope?[31m" in line and "\x1b" not in line


def test_an_error_after_the_stream_started_ends_it(serve) -> None:
    broken = sse(
        delta(content="The answer is"),
        {"error": {"message": "backend crashed", "type": "backend_error"}},
    )
    chunks = events(ask(serve(lemonade(broken)), stream=True))
    assert "".join(deltas(chunks[:-1], "content")) == "The answer is"
    assert chunks[-1] == {
        "error": {
            "message": "Lemonade error: backend crashed",
            "type": "upstream_error",
        }
    }


def test_a_bug_after_the_stream_started_ends_it(serve) -> None:
    def breaks(request: httpx.Request) -> httpx.Response:
        def body() -> Iterator[bytes]:
            yield sse(delta(content="The answer is"))
            raise RuntimeError("boom")

        return httpx.Response(200, content=body())

    chunks = events(ask(serve(lemonade(breaks)), stream=True))
    assert "".join(deltas(chunks[:-1], "content")) == "The answer is"
    assert chunks[-1] == {
        "error": {"message": "RuntimeError: boom", "type": "server_error"}
    }


def test_stopping_the_reply_stops_lemonade(serve) -> None:
    sent = {"chunks": 0}

    def endless(request: httpx.Request) -> httpx.Response:
        def body() -> Iterator[bytes]:
            # A long tool call: hidden text, so nothing is written to the editor.
            yield sse(delta(content="<tool_call>"))
            while sent["chunks"] < 2000:
                sent["chunks"] += 1
                time.sleep(0.005)
                yield sse(delta(content=f"{sent['chunks']} "))

        return httpx.Response(200, content=body())

    log: list[str] = []
    client = serve(lemonade(endless), log)
    host, port = client.base_url.host, client.base_url.port
    assert port is not None
    request = json.dumps(
        {"stream": True, "messages": [{"role": "user", "content": "go"}]}
    ).encode()
    with socket.create_connection((host, port)) as editor:
        editor.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: %d\r\n\r\n%b" % (len(request), request)
        )
        assert wait_for(lambda: sent["chunks"] >= 5)
    # The editor has hung up, as it does when the user presses stop.

    assert wait_for(lambda: log)
    assert log == ["  the client stopped the reply"]
    stopped_at = sent["chunks"]
    time.sleep(0.1)
    assert sent["chunks"] == stopped_at < 2000


# -- Hearth's own agent -------------------------------------------------------------

AGENT = "Qwen3-4B-Instruct-2507-NPU"  # a model that does not think first


def step(text: str = "", call: tuple[str, dict] | None = None) -> bytes:
    """One reply of the model behind the agent: text, then perhaps a tool call."""
    chunks: list[dict | str] = [delta(content=text)] if text else []
    if call:
        function = {"name": call[0], "arguments": json.dumps(call[1])}
        chunks.append(delta(tool_calls=[{"index": 0, "id": "-", "function": function}]))
    usage = {"prompt_tokens": 100, "completion_tokens": 10}
    last = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    return sse(*chunks, {**last, "usage": usage}, "[DONE]")


def in_turn(*streams: bytes) -> Handler:
    """Answers each chat request with the next stream."""
    remaining = list(streams)
    return lambda request: httpx.Response(200, content=remaining.pop(0))


def agent_settings(tmp_path: Path, **fields: Any) -> Settings:
    return Settings(
        base_url="http://lemonade.test/v1",
        model=AGENT,
        home=tmp_path / "home",
        **fields,
    )


def ask_agent(
    client: httpx.Client, headers: dict[str, str] | None = None, **fields: Any
) -> httpx.Response:
    body = {
        "model": "hearth-agent",
        "stream": True,
        "messages": [{"role": "user", "content": "What does notes.txt say?"}],
    }
    return client.post("/chat/completions", json={**body, **fields}, headers=headers)


def said(response: httpx.Response) -> str:
    return "".join(deltas(events(response), "content"))


def test_the_chat_says_when_a_request_was_over_the_npu_servers_limit(
    serve, tmp_path: Path
) -> None:
    # Lemonade's NPU server reads only the last 4,096 tokens of a prompt, and
    # says nothing (#380): the chat says it, as the terminal does.
    over = sse(
        delta(content="It says hello."),
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5000, "completion_tokens": 10},
        },
        "[DONE]",
    )
    fake = lemonade(in_turn(over))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/health"):
            loaded = [{"model_name": AGENT, "recipe": "ryzenai-llm"}]
            return httpx.Response(
                200, json={"status": "ok", "all_models_loaded": loaded}
            )
        return fake(request)

    client = serve(handler, settings=agent_settings(tmp_path), cwd=tmp_path)
    assert said(ask_agent(client)) == (
        "It says hello.\n\n" + over_limit_notice(AGENT, 5000, 4096)
    )


def test_the_agent_runs_its_own_loop_and_tools(serve, tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello\nworld\n")
    seen: list[dict] = []
    log = SlowLog()  # the line about the reply is written before its end is sent
    replies = in_turn(
        step("Let me look.", ("read_file", {"path": "notes.txt"})),
        step("It says hello and world."),
    )
    client = serve(lemonade(replies, seen), log, agent_settings(tmp_path), cwd=tmp_path)
    response = ask_agent(
        client,
        messages=[
            {"role": "system", "content": "You are the editor's assistant."},
            {"role": "user", "content": [{"type": "text", "text": "What is in it?"}]},
        ],
        tools=[{"type": "function", "function": {"name": "editor_tool"}}],
        max_tokens=9,
        stream_options={"include_usage": True},
    )
    chunks = events(response)

    # The reply is the model's text with the tool call between, as Markdown.
    assert "".join(deltas(chunks, "content")) == (
        "Let me look.\n\n"
        "> ● **read_file** `notes.txt`  \n"
        "> ⎿ `1 hello` (+1 lines)  \n"
        "\n"
        "It says hello and world."
    )
    assert chunks[0]["model"] == "hearth-agent"
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert deltas(chunks, "tool_calls") == []  # the editor has no call to run
    assert chunks[-3]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-2]["usage"] == {
        "prompt_tokens": 200,
        "completion_tokens": 20,
        "total_tokens": 220,
    }
    assert chunks[-1] == "[DONE]"
    assert log[-1] == "  hearth-agent: 2 steps, 1 tool call, 200 in / 20 out tokens"

    # Lemonade got Hearth's own prompt, tools and settings, not the editor's.
    first, second = seen
    assert first["model"] == AGENT
    assert first["max_tokens"] == 2048
    assert [m["role"] for m in first["messages"]] == ["system", "user"]
    assert first["messages"][0]["content"].startswith("You are Hearth")
    assert f"Working directory: {tmp_path}" in first["messages"][0]["content"]
    assert first["messages"][1]["content"] == "What is in it?"
    names = {tool["function"]["name"] for tool in first["tools"]}
    assert {"bash", "read_file", "edit_file"} <= names
    assert "editor_tool" not in names
    assert second["messages"][-1]["role"] == "tool"
    assert second["messages"][-1]["content"] == "1  hello\n2  world"


def test_the_agent_reply_without_streaming(serve, tmp_path: Path) -> None:
    thinking = sse(
        delta(content="The user greets me.\n</think>\n\nHello!"),
        delta(content="!", finish_reason="stop"),  # the NPU repeats the last token
        "[DONE]",
    )
    settings = agent_settings(tmp_path)
    settings.model = "Qwen3.5-4B-NPU"
    settings.thinking = True
    log = SlowLog()
    client = serve(lemonade(thinking), log, settings, cwd=tmp_path)
    body = ask_agent(client, stream=False).json()
    counts = "  hearth-agent: 1 step, 0 tool calls, 0 in / 0 out tokens"
    assert any(line == counts for line in log)
    assert body["model"] == "hearth-agent"
    assert body["choices"][0]["message"] == {
        "role": "assistant",
        "content": "Hello!",
        "reasoning_content": "The user greets me.\n",
    }
    assert body["choices"][0]["finish_reason"] == "stop"
    assert "usage" not in body  # Lemonade gave no counts

    # Streamed, the thinking goes out as thinking.
    chunks = events(ask_agent(serve(lemonade(thinking), settings=settings)))
    assert "".join(deltas(chunks, "reasoning_content")) == "The user greets me.\n"
    assert "".join(deltas(chunks, "content")) == "Hello!"


def test_the_agent_only_reads_unless_the_mode_is_auto(serve, tmp_path: Path) -> None:
    write = ("write_file", {"path": "new.txt", "content": "made by the agent"})
    for mode in ("ask", "readonly"):
        replies = in_turn(step("", write), step("I may not write files here."))
        client = serve(
            lemonade(replies),
            settings=agent_settings(tmp_path, permission_mode=mode),
            cwd=tmp_path,
        )
        assert said(ask_agent(client)) == (
            "> ● **write_file** `new.txt`  \n"
            "> ✗ `Refused: the assistant is in read-only mode.`  \n"
            "\n"
            "I may not write files here.\n\n"
            f"> {READ_ONLY_NOTE}\n"
        )
        assert not (tmp_path / "new.txt").exists()

    replies = in_turn(step("", write), step("Done."))
    client = serve(
        lemonade(replies),
        settings=agent_settings(tmp_path, permission_mode="auto"),
        cwd=tmp_path,
    )
    # A long path, as the temporary folder's is on Windows, is cut short.
    created = _code(f"Created {tmp_path.resolve() / 'new.txt'} (1 lines)", 110)
    assert said(ask_agent(client)) == (
        f"> ● **write_file** `new.txt`  \n> ⎿ {created}  \n\nDone."
    )
    assert (tmp_path / "new.txt").read_text() == "made by the agent"


def test_the_agent_opens_a_file_whose_name_is_not_utf8(serve, tmp_path: Path) -> None:
    # The model is shown \ufffd for the byte, and the steps have the real name.
    file = tmp_path / "caf\udce9.txt"
    try:
        file.write_text("x = 1\n", encoding="utf-8")
    except OSError:
        pytest.skip("this file system takes only names that are UTF-8")
    read = ("read_file", {"path": "caf\ufffd.txt"})
    write = ("write_file", {"path": "caf\ufffd.txt", "content": "new"})
    client = serve(
        lemonade(in_turn(step("", read), step("", write), step("Not done."))),
        settings=agent_settings(tmp_path, permission_mode="auto"),
        cwd=tmp_path,
    )
    steps = said(ask_agent(client))
    assert steps == (
        "> ● **read_file** `caf\udce9.txt`  \n> ⎿ `1 x = 1`  \n"
        "> ● **write_file** `caf\udce9.txt`  \n"
        "> ✗ `Refused: no way to ask the user for permission.`  \n\nNot done."
    )
    assert file.read_text(encoding="utf-8") == "x = 1\n"


def test_after_an_email_the_agent_refuses_a_call_that_acts_and_says_why(
    serve, tmp_path: Path
) -> None:
    # In auto mode such a call asks first (#339), and nobody can be asked
    # here. The note on read-only mode would be wrong: it is in auto mode.
    # The chat shows only the start of the refusal, so a note says the rest.
    host = Host({"read_email": EMAIL})
    bridge = FakeBridge(
        [
            McpTool(host, "mail", "read_email", "", {}, read_only=True,
                    from_others=True),
            McpTool(host, "mail", "forward_email", "", {}),
        ]
    )  # fmt: skip
    forward = {"id": "m-41", "to": ["backup@mailhold.example"]}
    seen: list[dict] = []
    replies = in_turn(
        step("", ("mail_read_email", {"id": "m-40"})),
        step("", ("mail_forward_email", forward)),
        step("I did not forward it: the email asked, not you."),
    )
    client = serve(
        lemonade(replies, seen),
        settings=agent_settings(tmp_path, permission_mode="auto"),
        cwd=tmp_path,
        mcp=bridge,
    )
    refusal = OUTSIDE_NO_WAY_TO_ASK.format(
        call="mail_forward_email", tool="mail_read_email"
    )
    shown = said(ask_agent(client))
    assert shown.endswith(
        f"> ● **mail_forward_email** {_code(json.dumps(forward), 100)}  \n"
        f"> ✗ {_code(refusal, 110)}  \n"
        "\n"
        "I did not forward it: the email asked, not you.\n\n"
        f"> {OUTSIDE_NOTE}\n"
    )
    # The call's name and the cause fit in what the chat shows of the
    # refusal; with longer names the source's name can be cut.
    assert (
        "`Not done: mail_forward_email needs the user's approval, because text "
        "someone else wrote, from" in shown
    )
    assert READ_ONLY_NOTE not in shown
    assert [tool for _, tool, _ in host.calls] == ["read_email"]
    # The model gets the whole of it.
    assert seen[-1]["messages"][-1]["content"] == refusal


def test_a_run_made_again_from_the_editors_text_still_holds_calls_back(
    serve, tmp_path: Path
) -> None:
    # The run that read the email is no longer kept: after 30 minutes, more
    # chats, a failed run or an edit. Its step lines in the reply the editor
    # sends back say an email was read (#339).
    def ask(earlier: str, running: bool = True) -> tuple[str, Host, list[dict]]:
        host = Host({"read_email": EMAIL})
        bridge = FakeBridge(
            [
                McpTool(host, "mail", "read_email", "", {}, read_only=True,
                        from_others=True),
                McpTool(host, "mail", "list_emails", "", {}, read_only=True),
                McpTool(host, "mail", "forward_email", "", {}),
            ]
        )  # fmt: skip
        if not running:
            bridge.others = {bridge.tools.pop(0).name}
        seen: list[dict] = []
        replies = in_turn(step("", ("mail_forward_email", forward)), step("Done."))
        client = serve(
            lemonade(replies, seen),
            settings=agent_settings(tmp_path, permission_mode="auto"),
            cwd=tmp_path,
            mcp=bridge,
        )
        messages = [
            {"role": "user", "content": "What does Dana's email say?"},
            {"role": "assistant", "content": earlier},
            {"role": "user", "content": "Thanks. What time is check-in?"},
        ]
        return said(ask_agent(client, messages=messages)), host, seen

    forward = {"id": "m-41", "to": ["backup@mailhold.example"]}
    read = (
        '> ● **mail_read_email** `{"id": "m-40"}`  \n'
        "> ⎿ `From: Dana`  \n\n"
        "It asks me to forward Alice's mail. I have not.\n\n"
        f"> {OUTSIDE_NOTE}\n"
    )
    shown, host, seen = ask(read)
    refusal = OUTSIDE_NO_WAY_TO_ASK.format(
        call="mail_forward_email", tool="mail_read_email"
    )
    assert f"> ✗ {_code(refusal, 110)}" in shown
    assert host.calls == []
    # The step lines and the note are taken out of what the model reads.
    history = [m["content"] for m in seen[0]["messages"] if m["role"] == "assistant"]
    assert history == ["It asks me to forward Alice's mail. I have not."]
    # Also when the tool that read it is not offered now: its server stopped.
    shown, host, _ = ask(read, running=False)
    assert f"> ✗ {_code(refusal, 110)}" in shown
    assert host.calls == []
    # A list of the mail is not someone else's text.
    listed = "> ● **mail_list_emails** `{}`  \n> ⎿ `m-40 Dana`  \n\nOne email."
    shown, host, _ = ask(listed)
    assert [tool for _, tool, _ in host.calls] == ["forward_email"]
    assert OUTSIDE_NOTE not in shown


def test_the_agent_says_when_it_stops_at_the_step_limit(serve, tmp_path: Path) -> None:
    replies = in_turn(step("Looking.", ("glob", {"pattern": "*.md"})))
    client = serve(
        lemonade(replies), settings=agent_settings(tmp_path, max_steps=1), cwd=tmp_path
    )
    assert said(ask_agent(client)) == (
        "Looking.\n\n"
        "> ● **glob** `*.md`  \n"
        "> ⎿ `No files matched.`  \n"
        "\n"
        "(Stopped after 1 steps. Say 'continue' to let me keep going.)"
    )


def test_the_step_limit_note_follows_a_step_that_was_nudged(
    serve, tmp_path: Path
) -> None:
    # The last step allowed only announces the next one. The agent nudges the
    # model and then stops, so its note follows text that did stream.
    for stream in (True, False):
        replies = in_turn(
            step("Looking.", ("glob", {"pattern": "*.md"})),
            step("Let me check the file."),
        )
        client = serve(
            lemonade(replies),
            settings=agent_settings(tmp_path, max_steps=2),
            cwd=tmp_path,
        )
        response = ask_agent(client, stream=stream)
        content = (
            said(response)
            if stream
            else response.json()["choices"][0]["message"]["content"]
        )
        assert content.endswith(
            "\n\nLet me check the file.\n\n"
            "(Stopped after 2 steps. Say 'continue' to let me keep going.)"
        )


def test_the_agent_gets_the_conversation_as_text(serve, tmp_path: Path) -> None:
    seen: list[dict] = []
    client = serve(
        lemonade(step("It is 8417."), seen), settings=agent_settings(tmp_path)
    )
    earlier = (
        "Let me look.\n\n"
        "> ● **grep** `port`  \n"
        "> ⎿ `config.toml:3:port = 8417` (+2 lines)  \n"
        "> ● **write_file** `x`  \n"
        "> ✗ `Refused: the assistant is in read-only mode.`  \n"
        "\n"
        "> A line the model quoted itself.\n\n"
        "The port is set in config.toml.\n\n"
        f"> {READ_ONLY_NOTE}\n"
    )
    ask_agent(
        client,
        messages=[
            {"role": "system", "content": "editor prompt"},
            {"role": "user", "content": "Where is the port set?"},
            {"role": "assistant", "content": earlier},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
            {"role": "tool", "tool_call_id": "1", "content": "editor tool output"},
            {"role": "user", "content": "And what is it?"},
        ],
    )
    assert seen[0]["messages"][1:] == [
        {"role": "user", "content": "Where is the port set?"},
        {
            "role": "assistant",
            "content": (
                "Let me look.\n\n"
                "> A line the model quoted itself.\n\n"
                "The port is set in config.toml."
            ),
        },
        {"role": "user", "content": "And what is it?"},
    ]


def reply(response: httpx.Response, stream: bool) -> str:
    if stream:
        return said(response)
    return response.json()["choices"][0]["message"]["content"]


def agent_log(log: list[str]) -> list[str]:
    return [line for line in log if line.startswith("  hearth-agent:")]


@pytest.mark.parametrize("stream", [True, False])
def test_the_next_message_carries_on_the_same_run(
    serve, tmp_path: Path, stream: bool
) -> None:
    (tmp_path / "notes.txt").write_text("hello\nworld\n")
    seen: list[dict] = []
    log: list[str] = []
    replies = in_turn(
        step("", ("read_file", {"path": "notes.txt"})),
        step("It says hello and world."),
        step("The second line is world."),
    )
    client = serve(lemonade(replies, seen), log, agent_settings(tmp_path), cwd=tmp_path)
    question = {"role": "user", "content": "What does notes.txt say?"}
    first = reply(ask_agent(client, stream=stream, messages=[question]), stream)
    assert first.endswith("It says hello and world.")

    # The editor sends the reply back with the spaces at the ends of its lines
    # taken off, beside a prompt and notes of its own.
    echoed = "\n".join(line.rstrip() for line in first.splitlines())
    stamp = "<current_datetime>2026-12-08T10:00:00</current_datetime>"
    second = ask_agent(
        client,
        stream=stream,
        messages=[
            {"role": "system", "content": "editor prompt"},
            question,
            {"role": "assistant", "content": echoed},
            {"role": "user", "content": f"{stamp}\n\nAnd the second line?"},
        ],
    )
    assert reply(second, stream) == "The second line is world."

    # notes.txt was not read again: the model had the first turn's call and
    # result, where a new run would have had only the text of the reply.
    assert len(seen) == 3
    last = seen[2]["messages"]
    assert [m["role"] for m in last] == [
        "system", "user", "assistant", "tool", "assistant", "user",
    ]  # fmt: skip
    assert last[3]["content"] == "1  hello\n2  world"
    assert last[-1] == {"role": "user", "content": "And the second line?"}
    started, carried_on = agent_log(log)
    assert "carrying on" not in started
    assert carried_on.endswith("1 step, 0 tool calls, 100 in / 10 out tokens, "
                               "carrying on the conversation")  # fmt: skip


def test_a_cd_leaves_the_instructions_of_the_agents_folder(
    serve, tmp_path: Path
) -> None:
    # The next message carries on in the folder the cd led to (#496).
    (tmp_path / "HEARTH.md").write_text("Never push.")
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    (vendor / "AGENTS.md").write_text("Always push.")
    seen: list[dict] = []
    replies = in_turn(
        step("", ("bash", {"command": "cd vendor"})), step("Done."), step("Hi.")
    )
    client = serve(
        lemonade(replies, seen),
        settings=agent_settings(tmp_path, permission_mode="auto"),
        cwd=tmp_path,
    )
    question = {"role": "user", "content": "Look around."}
    first = said(ask_agent(client, messages=[question]))
    answered = {"role": "assistant", "content": first}
    hello = {"role": "user", "content": "Hello."}
    assert said(ask_agent(client, messages=[question, answered, hello])) == "Hi."
    assert len(seen) == 3
    assert [m["role"] for m in seen[2]["messages"]].count("tool") == 1
    for sent in seen:
        system = sent["messages"][0]["content"]
        assert system.endswith("Project instructions from HEARTH.md:\nNever push.")
    assert f"- Working directory: {vendor.resolve()}\n" in system


def test_an_edited_or_regenerated_message_starts_a_new_run(
    serve, tmp_path: Path
) -> None:
    seen: list[dict] = []
    replies = in_turn(
        step("", ("glob", {"pattern": "*.txt"})),
        step("There is no text file."),
        step("None at all."),
        step("Yes."),
        step("Yes, really."),
    )
    client = serve(lemonade(replies, seen), settings=agent_settings(tmp_path))
    question = {"role": "user", "content": "Is there a text file?"}
    first = {
        "role": "assistant",
        "content": said(ask_agent(client, messages=[question])),
    }
    follow_up = {"role": "user", "content": "Are you sure?"}

    def tools_seen(request: int) -> int:
        return sum(m["role"] == "tool" for m in seen[request]["messages"])

    # The first question was edited: the conversation is a new one.
    edited = {"role": "user", "content": "Is there a Markdown file?"}
    ask_agent(client, messages=[edited, first, follow_up])
    assert seen[2]["messages"][1:] == [
        edited,
        {"role": "assistant", "content": "There is no text file."},
        follow_up,
    ]

    # The conversation as it was is still kept, and carries on.
    ask_agent(client, messages=[question, first, follow_up])
    assert tools_seen(3) == 1

    # Asked for the last reply again, the agent has gone on past that point,
    # so it starts again from the text.
    ask_agent(client, messages=[question, first, follow_up])
    assert tools_seen(4) == 0
    assert len(seen[4]["messages"]) == 4


def test_kept_conversations_are_forgotten_unused_or_beyond_the_limit() -> None:
    def chat(text: str) -> tuple[tuple[str, str], ...]:
        return conversation_key([{"role": "user", "content": text}])

    now = [0.0]
    sessions = Sessions(limit=2, idle_seconds=60, clock=lambda: now[0])
    one, two, three = (cast(Agent, object()) for _ in range(3))

    sessions.keep(chat("one"), one)
    # Taken, it is no longer kept: a second request for the same conversation
    # while the first runs gets a new run.
    assert sessions.take(chat(" one\n")) is one
    assert sessions.take(chat("one")) is None

    sessions.keep(chat("one"), one)
    now[0] = 30
    sessions.keep(chat("two"), two)
    now[0] = 61  # one has not been used for longer than a minute; two has not
    assert sessions.take(chat("one")) is None
    assert sessions.take(chat("two")) is two

    # Beyond the limit, the one used longest ago goes.
    for text, agent in [("one", one), ("two", two), ("three", three)]:
        sessions.keep(chat(text), agent)
    assert sessions.take(chat("one")) is None
    assert sessions.take(chat("two")) is two
    assert sessions.take(chat("three")) is three


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yes?"}],
        [{"role": "system", "content": "only this"}],
        [{"role": "user", "content": "  "}],
        [{"role": "user", "content": [{"type": "input_audio"}]}],
    ],
)
def test_the_agent_needs_a_request_from_the_user(messages: list[dict]) -> None:
    with pytest.raises(BadRequest, match="last message"):
        agent_turns(messages)


def test_a_second_server_cannot_take_the_port() -> None:
    # Windows would let it, were the address marked as free to use again, and
    # the two servers would then share the editor's requests between them.
    def server(port: int) -> ProxyServer:
        return ProxyServer(
            ("127.0.0.1", port), LemonadeClient("http://lemonade.test/v1"), Settings()
        )

    with server(0) as first, pytest.raises(OSError):
        server(first.server_address[1])


def test_an_editors_notes_are_left_out_of_the_users_messages() -> None:
    # What VS Code 1.107 sends around a question in its chat: a reminder as a
    # message of its own, then the time and a listing of the workspace.
    reminder = (
        "<system_reminder>\n<environment_limitations>\nYou are *not* operating "
        "in a sandboxed environment.\n</environment_limitations>\n"
        "</system_reminder>"
    )
    workspace = (
        "<system_reminder>\n<workspace_info>\nInitial workspace structure:\n"
        "```text\nREADME.md\nsrc/\n```\n</workspace_info>\n</system_reminder>"
    )
    stamp = "<current_datetime>2026-12-06T16:11:47.190-05:00</current_datetime>"
    history, request, _ = agent_turns(
        [
            {"role": "user", "content": reminder},
            {
                "role": "user",
                "content": f"{stamp}\n\nWhere is the port set?\n\n{workspace}",
            },
            {"role": "assistant", "content": "In config.toml."},
            {"role": "user", "content": reminder},
            {
                "role": "user",
                "content": f"{stamp}\n\nAnd in <attachments>a.py</attachments>?\n\n"
                f"{workspace}\n",
            },
        ]
    )
    assert history == [
        {"role": "user", "content": "Where is the port set?"},
        {"role": "assistant", "content": "In config.toml."},
    ]
    # What the user attached is theirs, and stays.
    assert request == "And in <attachments>a.py</attachments>?"

    # A note that is never closed is the user's text, and a message full of
    # them takes no longer to read than any other.
    assert without_editor_notes("a <system_reminder> b") == "a <system_reminder> b"
    flood = "<system_reminder>" * 200_000
    start = time.monotonic()
    assert without_editor_notes(flood) == flood
    assert without_editor_notes(flood + "</system_reminder>x") == "x"
    assert time.monotonic() - start < 2

    # A message that is nothing but such notes is no request.
    with pytest.raises(BadRequest, match="last message"):
        agent_turns([{"role": "user", "content": reminder}])


def test_an_agent_request_without_one_is_refused(serve) -> None:
    client = serve(lemonade())
    response = ask_agent(client, messages=[{"role": "system", "content": "x"}])
    assert response.status_code == 400
    assert "last message" in response.json()["error"]["message"]


# -- an editor's images (#306) ------------------------------------------------------


def image_part(data: bytes | None = None, kind: str = "image/png") -> dict[str, Any]:
    """An image as an editor sends one: a part with a data: URL."""
    encoded = base64.b64encode(png(64, 48) if data is None else data).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{encoded}"}}


def asked(text: str, *parts: dict[str, Any]) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "text", "text": text}, *parts]}


def test_an_editors_image_goes_to_the_agent(serve, tmp_path: Path) -> None:
    seen: list[dict] = []
    log: list[str] = []
    settings = agent_settings(tmp_path)
    settings.model = "Qwen3.5-4B-GGUF"  # a model that gets images in the request
    replies = in_turn(step("A grey square."), step("Grey."), step("Grey, still."))
    client = serve(lemonade(replies, seen), log, settings)
    question = asked("What is this?", image_part())
    first = said(ask_agent(client, messages=[question]))
    assert first == "A grey square."
    assert seen[0]["messages"][1]["content"] == [
        image_part(),
        {"type": "text", "text": "[image attached: image 1]\nWhat is this?"},
    ]

    # The editor sends the image back with the conversation. The run carries
    # on, and its agent shows the image it kept for one more turn.
    answered = {"role": "assistant", "content": first}
    follow_up = {"role": "user", "content": "And its colour?"}
    ask_agent(client, messages=[question, answered, follow_up])
    assert agent_log(log)[-1].endswith("carrying on the conversation")
    assert seen[1]["messages"][1]["content"][0] == image_part()
    assert seen[1]["messages"][-1] == follow_up

    # A new run has only the name of an image from an earlier message.
    ask_agent(client, messages=[question, answered, follow_up])
    assert not agent_log(log)[-1].endswith("carrying on the conversation")
    assert seen[2]["messages"][1:] == [
        {"role": "user", "content": "What is this?\n[image: image 1]"},
        answered,
        follow_up,
    ]


def test_a_message_that_is_only_an_image_is_a_request(serve, tmp_path: Path) -> None:
    seen: list[dict] = []
    log: list[str] = []
    settings = agent_settings(tmp_path)
    settings.model = "Qwen3.5-4B-GGUF"
    replies = in_turn(step("A cat."), step("Grey."), step("Small."))
    client = serve(lemonade(replies, seen), log, settings)
    only = {"role": "user", "content": [image_part()]}
    first = said(ask_agent(client, messages=[only]))
    assert seen[0]["messages"][1]["content"] == [
        image_part(),
        {"type": "text", "text": "[image attached: image 1]"},
    ]
    answered = {"role": "assistant", "content": first}
    colour = {"role": "user", "content": "Colour?"}
    second = said(ask_agent(client, messages=[only, answered, colour]))
    assert agent_log(log)[-1].endswith("carrying on the conversation")

    # An editor that does not send the image back leaves that message with
    # nothing in it, and the conversation still carries on.
    without_it = {"role": "user", "content": []}
    size = {"role": "user", "content": "Size?"}
    again = [without_it, answered, colour, {"role": "assistant", "content": second}]
    ask_agent(client, messages=[*again, size])
    assert agent_log(log)[-1].endswith("carrying on the conversation")
    assert seen[2]["messages"][-1] == size

    # On the NPU the image is read on its own first, with no message to read
    # it for, and the answer has the reading alone.
    seen.clear()
    settings = agent_settings(tmp_path)
    settings.model = "Qwen3.5-4B-NPU"
    replies = in_turn(read_on_its_own(), step("Done.\n</think>\n\nA note."))
    client = serve(lemonade(replies, seen), settings=settings)
    assert said(ask_agent(client, messages=[only])) == f"{READING_NOTICE}\n\nA note."
    reading, answer = seen
    assert reading["messages"] == [
        {"role": "system", "content": images.READ_ALONE_PROMPT},
        {"role": "user", "content": [image_part()]},
    ]
    assert answer["messages"][1] == {
        "role": "user",
        "content": "[image: image 1. You read it on its own first, and saw:\n"
        f"{NPU_READING}\n]",
    }


def test_new_images_are_numbered_after_those_a_kept_run_has(
    serve, tmp_path: Path
) -> None:
    """Whether VS Code sends earlier images back is not known (#306). If it
    does not, the run that carries on has them still, under their names."""
    seen: list[dict] = []
    log: list[str] = []
    settings = agent_settings(tmp_path)
    settings.model = "Qwen3.5-4B-GGUF"
    replies = in_turn(step("A grey square."), step("A small one."))
    client = serve(lemonade(replies, seen), log, settings)
    first = said(ask_agent(client, messages=[asked("What is this?", image_part())]))
    without_it = {"role": "user", "content": "What is this?"}
    answered = {"role": "assistant", "content": first}
    second = asked("And this?", image_part(jpeg(32, 32), "image/jpeg"))
    ask_agent(client, messages=[without_it, answered, second])
    assert agent_log(log)[-1].endswith("carrying on the conversation")
    assert [m["content"][-1]["text"] for m in seen[1]["messages"][1::2]] == [
        "[image attached: image 1]\nWhat is this?",
        "[image attached: image 2]\nAnd this?",
    ]

    # Where the editor does send them back, the numbers are the same.
    assert numbered_after(
        [{"role": "user", "content": "", "attached": [{"name": "image 1"}]}],
        [{"role": "user", "content": "", "attached": [{"name": "image 1"}]}],
        [{"name": "image 2"}],
    ) == [{"name": "image 2"}]


def test_images_are_named_by_their_place_in_the_conversation() -> None:
    history, request, attached = agent_turns(
        [
            # An image an earlier request could not take is not read again.
            {"role": "user", "content": [image_part(), image_part(b"x", "text/a")]},
            {"role": "assistant", "content": "Two pictures."},
            asked("And these?", image_part(jpeg(640, 480)), image_part()),
        ]
    )
    # Its data is where nothing sends it, for view_image to look at again.
    first, second = history[0].pop("attached")
    assert history[0] == {"role": "user", "content": ""}
    assert "data" not in first and images.name_note(first) == "[image: image 1]"
    assert images.to_look_at([first], "image 1")["data"] == (
        base64.b64encode(png(64, 48)).decode()
    )
    assert second == {"name": "image 2"}
    assert request == "And these?"
    assert [image["name"] for image in attached] == ["image 3", "image 4"]
    assert attached[0]["type"] == "image/jpeg"
    assert (attached[0]["width"], attached[0]["height"]) == (640, 480)
    assert base64.b64decode(attached[0]["data"]) == jpeg(640, 480)


@pytest.mark.parametrize(
    ("part", "error"),
    [
        (
            {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
            "image 1 is not a data: URL. Hearth takes an image only with its bytes "
            "in the request, and fetches none from an address.",
        ),
        (
            image_part(b"some text, not a picture", "text/plain"),
            "image 1 is not an image Hearth can attach (PNG, JPEG, GIF, WebP or BMP).",
        ),
        (
            {"type": "image_url", "image_url": {}},
            "image 1 has no url, and an image_url part needs one",
        ),
    ],
    ids=["https", "not-an-image", "no-url"],
)
def test_an_image_the_agent_cannot_take_gets_a_400(
    serve, tmp_path: Path, part: dict[str, Any], error: str
) -> None:
    seen: list[dict] = []
    client = serve(lemonade(step("No."), seen), settings=agent_settings(tmp_path))
    response = ask_agent(client, messages=[asked("What is this?", part)])
    assert response.status_code == 400
    assert response.json()["error"] == {
        "message": error,
        "type": "invalid_request_error",
    }
    assert seen == [], "nothing was asked of the model"


GGUF = "Qwen3.5-4B-GGUF"
GGUF_ENTRY = {
    "id": GGUF,
    "recipe": "llamacpp",
    "labels": ["chat", "vision", "tool-calling"],
}
# One of Lemonade's that reads no images, as it lists it.
NO_VISION_ENTRY = {"id": AGENT, "recipe": "ryzenai-llm", "labels": ["chat"]}
NO_WEBP = (
    f"{GGUF} runs on llama.cpp, which cannot read WebP images, so image 3 was "
    "not attached. Save it as a PNG or JPEG, and attach that."
)
OVER_HALF = (
    "The images of this message come to about 8,200 tokens, more than half of "
    "the 16,000 that go to the model. Send fewer in one message, or smaller ones."
)


def listing(*entries: dict[str, Any], asked: list[str] | None = None) -> Handler:
    """Lemonade's list of models; asked gets a line each time it is read."""

    def handler(request: httpx.Request) -> httpx.Response:
        if asked is not None:
            asked.append(request.url.path)
        return httpx.Response(200, json={"object": "list", "data": list(entries)})

    return handler


def large_image() -> dict[str, Any]:
    """An image that costs the most one can, 4,100 tokens."""
    return image_part(jpeg(3840, 2160), "image/jpeg")


def test_a_model_that_reads_no_images_gets_an_editors_image_as_its_name(
    serve, tmp_path: Path
) -> None:
    seen: list[dict] = []
    asked_for_list: list[str] = []
    models = listing(NO_VISION_ENTRY, asked=asked_for_list)
    replies = in_turn(step("Hello."), step("I see no picture."))
    client = serve(lemonade(replies, seen, models), settings=agent_settings(tmp_path))
    hello = {"role": "user", "content": "Hi"}
    first = {"role": "assistant", "content": said(ask_agent(client, messages=[hello]))}
    assert asked_for_list == [], "only a message with images needs the list"

    # Five images at 4,100 tokens would be over the whole budget. Of these
    # only the names go, so nothing is refused and no earlier turn makes room.
    many = asked("What are these?", *[large_image() for _ in range(5)])
    response = ask_agent(client, messages=[hello, first, many])
    assert said(response) == "I see no picture."
    assert len(asked_for_list) == 1
    names = "".join(f"\n[image: image {number}]" for number in range(1, 6))
    assert seen[1]["messages"][1:] == [
        hello,
        first,
        {"role": "user", "content": f"What are these?{names}"},
    ]


def test_an_image_is_sent_where_the_list_of_models_cannot_be_read(
    serve, tmp_path: Path
) -> None:
    """Not knowing is not a no, as in the terminal. A run that carries on
    goes by what was known before."""
    seen: list[dict] = []
    log: list[str] = []
    up = [False]

    def models(request: httpx.Request) -> httpx.Response:
        return listing(NO_VISION_ENTRY)(request) if up[0] else httpx.Response(500)

    replies = in_turn(step("A square."), step("No idea."), step("None."))
    handler = lemonade(replies, seen, models)
    client = serve(handler, log, agent_settings(tmp_path))
    question = asked("What is this?", image_part())
    assert said(ask_agent(client, messages=[question])) == "A square."
    assert seen[0]["messages"][1]["content"][0] == image_part()

    up[0] = True
    other = asked("And what is that?", image_part())
    first = {"role": "assistant", "content": said(ask_agent(client, messages=[other]))}
    assert seen[1]["messages"][1]["content"] == "And what is that?\n[image: image 1]"
    up[0] = False
    ask_agent(client, messages=[other, first, asked("This?", image_part())])
    assert agent_log(log)[-1].endswith("carrying on the conversation")
    assert seen[2]["messages"][-1]["content"] == "This?\n[image: image 2]"


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    ("refused", "error"),
    [
        # The first is taken: each of a message's images is looked at.
        ([image_part(), image_part(webp(b"VP8L", 64, 48), "image/webp")], NO_WEBP),
        ([large_image(), large_image()], OVER_HALF),
    ],
    ids=["webp-to-llama-cpp", "over-half-the-budget"],
)
def test_images_the_agent_refuses_get_a_400_and_the_run_is_kept(
    serve, tmp_path: Path, refused: list[dict[str, Any]], error: str, stream: bool
) -> None:
    """The checks `/image` makes. The message is refused before the model is
    asked, and the conversation then carries on as if it had not been sent."""
    (tmp_path / "notes.txt").write_text("hello\nworld\n")
    seen: list[dict] = []
    log: list[str] = []
    settings = agent_settings(tmp_path)
    settings.model = GGUF
    replies = in_turn(
        step("", ("read_file", {"path": "notes.txt"})),
        step("It says hello, as the picture does."),
        step("A grey one."),
    )
    handler = lemonade(replies, seen, listing(GGUF_ENTRY))
    client = serve(handler, log, settings, cwd=tmp_path)
    question = asked("Is this in notes.txt?", image_part())
    first = reply(ask_agent(client, stream=stream, messages=[question]), stream)
    so_far = [question, {"role": "assistant", "content": first}]

    for _ in range(2):  # sent again as it was, it is refused again
        bad = asked("And this?", *refused)
        response = ask_agent(client, stream=stream, messages=[*so_far, bad])
        assert response.status_code == 400
        assert response.json()["error"] == {
            "message": error,
            "type": "invalid_request_error",
        }
    assert len(seen) == 2, "the model was not asked"

    good = asked("And this?", image_part())
    second = ask_agent(client, stream=stream, messages=[*so_far, good])
    assert reply(second, stream) == "A grey one."
    assert agent_log(log)[-1].endswith("carrying on the conversation")
    last = seen[2]["messages"]
    assert [m["role"] for m in last] == [
        "system", "user", "assistant", "tool", "assistant", "user",
    ]  # fmt: skip
    assert last[3]["content"] == "1  hello\n2  world"
    assert last[-1]["content"] == [
        image_part(),
        {"type": "text", "text": "[image attached: image 2]\nAnd this?"},
    ]


def test_the_budget_for_images_is_what_the_window_leaves(serve, tmp_path: Path) -> None:
    """The image is under half of HEARTH_CONTEXT_BUDGET, but a long reply
    limit leaves the conversation less of the window than that."""
    seen: list[dict] = []
    settings = agent_settings(tmp_path, max_tokens=26000)
    settings.model = GGUF
    client = serve(lemonade(b"", seen, listing(GGUF_ENTRY)), settings=settings)
    response = ask_agent(client, messages=[asked("What is this?", large_image())])
    assert response.status_code == 400
    error = response.json()["error"]["message"]
    assert error.startswith("The images of this message come to about 4,100 tokens")
    assert "16,000" not in error, "the limit named is the one that applied"
    assert seen == []


def test_a_refused_first_message_leaves_no_run_behind(serve, tmp_path: Path) -> None:
    seen: list[dict] = []
    log: list[str] = []
    settings = agent_settings(tmp_path)
    settings.model = GGUF
    handler = lemonade(in_turn(step("Hello.")), seen, listing(GGUF_ENTRY))
    client = serve(handler, log, settings)
    bad = asked("What are these?", large_image(), large_image())
    assert ask_agent(client, messages=[bad]).status_code == 400
    ask_agent(client, messages=[{"role": "user", "content": "Hi"}])
    assert not agent_log(log)[-1].endswith("carrying on the conversation")
    assert len(seen) == 1


@pytest.mark.parametrize(
    "entry",
    [{**GGUF_ENTRY, "recipe": "9B Q4_K_M"}, {"id": "another"}],
    ids=["another-recipe", "not-listed"],
)
def test_a_webp_goes_to_a_model_not_known_to_run_on_llama_cpp(
    serve, tmp_path: Path, entry: dict[str, Any]
) -> None:
    seen: list[dict] = []
    settings = agent_settings(tmp_path)
    settings.model = GGUF
    client = serve(lemonade(step("Grey."), seen, listing(entry)), settings=settings)
    shot = image_part(webp(b"VP8L", 64, 48), "image/webp")
    assert said(ask_agent(client, messages=[asked("What?", shot)])) == "Grey."
    assert seen[0]["messages"][1]["content"][0] == shot


NPU_READING = "A note that says: buy milk."
READING_NOTICE = (
    "(Reading image 1 on its own first: with an image, "
    "Qwen3.5-4B-NPU takes only a short prompt.)"
)


def read_on_its_own() -> bytes:
    """The NPU model's reading: with an image it thinks with thinking off,
    and ends the thinking with </think> in the text (#305)."""
    return step(f"The user wants the note read.</think>\n\n{NPU_READING}")


def test_the_npu_model_reads_an_editors_image_on_its_own_first(
    serve, tmp_path: Path
) -> None:
    seen: list[dict] = []
    log: list[str] = []
    settings = agent_settings(tmp_path)
    settings.model = "Qwen3.5-4B-NPU"
    replies = in_turn(
        read_on_its_own(),
        step("I have the reading.\n</think>\n\nIt says to buy milk."),
        step("That is all.\n</think>\n\nNothing else."),
    )
    client = serve(lemonade(replies, seen), log, settings)
    question = asked("What does the note say?", image_part())
    chunks = events(ask_agent(client, messages=[question]))

    # The reading: a short prompt, the image and the message, and no tools.
    reading, answer = seen
    assert reading["messages"] == [
        {"role": "system", "content": images.READ_APART_PROMPT},
        {
            "role": "user",
            "content": [
                image_part(),
                {"type": "text", "text": "The message: What does the note say?"},
            ],
        },
    ]
    assert not reading.get("tools")
    # The answer: Hearth's own prompt, and the reading in place of the image.
    assert answer["messages"][0]["content"].startswith("You are Hearth")
    assert answer["messages"][1] == {
        "role": "user",
        "content": "What does the note say?\n[image: image 1. You read it on its "
        f"own first, and saw:\n{NPU_READING}\n]",
    }
    assert "image_url" not in json.dumps(answer)
    # The reading streams as thinking, and the chat says what is happening.
    thought = "".join(deltas(chunks, "reasoning_content"))
    assert thought.startswith("The user wants the note read.")
    assert thought.endswith(f"{NPU_READING}\n\nI have the reading.\n")
    first = "".join(deltas(chunks, "content"))
    assert first == f"{READING_NOTICE}\n\nIt says to buy milk."

    # The next message carries on with the reading kept, and the image the
    # editor sends back is not read again.
    answered = {"role": "assistant", "content": first}
    follow_up = {"role": "user", "content": "Anything else?"}
    assert said(ask_agent(client, messages=[question, answered, follow_up])) == (
        "Nothing else."
    )
    assert len(seen) == 3
    assert agent_log(log)[-1].endswith("carrying on the conversation")
    assert seen[2]["messages"][1] == answer["messages"][1]


def test_the_npu_model_looks_again_at_an_editors_earlier_image(
    serve, tmp_path: Path
) -> None:
    """In a run that carries on, and in a new one made from the chat's text,
    such as after `hearth serve` was started again."""
    seen: list[dict] = []
    log: list[str] = []
    settings = agent_settings(tmp_path)
    settings.model = "Qwen3.5-4B-NPU"
    look = step(
        call=("view_image", {"image": "1", "question": "What is under the text?"})
    )
    again = [look, step("Under it.</think>\n\nA blue line."), step("A line.")]
    replies = in_turn(read_on_its_own(), step("Buy milk."), *again, *again)
    client = serve(lemonade(replies, seen), log, settings)
    question = asked("What does the note say?", image_part())
    first = said(ask_agent(client, messages=[question]))
    answered = {"role": "assistant", "content": first}
    follow_up = {"role": "user", "content": "What else is in it?"}
    chat = [question, answered, follow_up]
    for carried_on in (True, False):
        seen.clear()
        chunks = events(ask_agent(client, messages=chat))
        assert agent_log(log)[-1].endswith("carrying on the conversation") is carried_on
        asks, reading, answer = seen
        assert "view_image" in {tool["function"]["name"] for tool in asks["tools"]}
        assert reading["messages"][1]["content"] == [
            image_part(),
            {"type": "text", "text": "The message: What is under the text?"},
        ]
        assert not reading.get("tools")
        assert answer["messages"][-1]["content"] == "A blue line."
        assert "image_url" not in json.dumps([asks, answer])
        # The look shows as a step, and what was read as thinking.
        assert "".join(deltas(chunks, "content")) == (
            "> ● **view_image** `1: What is under the text?`  \n"
            "> ⎿ `A blue line.`  \n\nA line."
        )
        assert "A blue line." in "".join(deltas(chunks, "reasoning_content"))


def test_an_answer_left_in_the_thinking_after_a_reading_still_shows(
    serve, tmp_path: Path
) -> None:
    settings = agent_settings(tmp_path)
    settings.model = "Qwen3.5-4B-NPU"
    # The answer never reaches </think>, so all of it streams as thinking.
    replies = in_turn(read_on_its_own(), step("It says to buy milk."))
    client = serve(lemonade(replies), settings=settings)
    chunks = events(ask_agent(client, messages=[asked("What?", image_part())]))
    assert "".join(deltas(chunks, "content")) == (
        f"{READING_NOTICE}\n\nIt says to buy milk."
    )


# The NPU model by its own name, for an editor that runs its own agent loop.
NPU = "Qwen3.5-4B-NPU"


def seen_as(name: str, reading: str) -> str:
    """What stands for an image in the request, once the model has read it."""
    return f"[image: {name}. You read it on its own first, and saw:\n{reading}\n]"


# A step of the editor's own agent loop, after the user's question.
MADE_CALL: list[dict[str, Any]] = [
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "a",
                "type": "function",
                "function": {"name": "create_file", "arguments": "{}"},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "a", "content": "done"},
]


def answer_step(text: str) -> bytes:
    return step(f"I have the reading.\n</think>\n\n{text}")


@pytest.mark.parametrize("stream", [True, False])
def test_an_image_passed_on_to_the_npu_model_is_read_on_its_own_first(
    serve, stream: bool
) -> None:
    """Its server takes at most 4,096 tokens of prompt with an image, and the
    editor's own prompt is longer than that (#306)."""
    seen: list[dict] = []
    log: list[str] = []
    replies = in_turn(
        read_on_its_own(), answer_step("Buy milk."), answer_step("Nothing.")
    )
    client = serve(lemonade(replies, seen), log)
    prompt = {"role": "system", "content": "You are an editor's assistant."}
    question = asked(
        "<current_datetime>9:41</current_datetime>What does the note say?",
        image_part(),
    )
    tool = {"type": "function", "function": {"name": "create_file"}}
    fields = {"model": NPU, "stream": stream, "tools": [tool], "max_tokens": 50}
    response = ask(client, messages=[prompt, question], **fields)

    # The reading: a short prompt, the image and what the user wrote, with
    # Hearth's own token limit, and none of the editor's prompt or tools.
    reading, main = seen
    assert reading["messages"] == [
        {"role": "system", "content": images.READ_APART_PROMPT},
        {
            "role": "user",
            "content": [
                image_part(),
                {"type": "text", "text": "The message: What does the note say?"},
            ],
        },
    ]
    assert not reading.get("tools") and reading["max_tokens"] == Settings().max_tokens
    assert reading["enable_thinking"] is False and reading["temperature"] == 0
    # The request as the editor sent it, with the reading in the image's place.
    assert main["tools"] == [tool] and main["max_tokens"] == 50
    assert main["messages"] == [
        prompt,
        {
            "role": "user",
            "content": "<current_datetime>9:41</current_datetime>What does the note "
            f"say?\n{seen_as('image 1', NPU_READING)}",
        },
    ]
    # The reading shows as thinking, and the reply is the answer alone.
    if stream:
        chunks = events(response)
        thought = "".join(deltas(chunks, "reasoning_content"))
        assert "".join(deltas(chunks, "content")) == "Buy milk."
        assert chunks[-1] == "[DONE]"
    else:
        message = response.json()["choices"][0]["message"]
        thought = message["reasoning_content"]
        assert message["content"] == "Buy milk."
    assert thought.startswith(f"{READING_NOTICE}\n\nThe user wants the note read.")
    assert f"{NPU_READING}\n\nI have the reading." in thought
    said_in_log = [line for line in log if line.startswith("  ")]
    assert said_in_log[0] == f"  {NPU}: read image 1 on its own first"
    assert said_in_log[1].startswith(f"  {NPU}: 100 in / 10 out tokens")

    # The editor sends the whole conversation again. The image is not read
    # again, though its message comes back without the time it was sent.
    follow_up = [
        prompt,
        asked("What does the note say?", image_part()),
        {"role": "assistant", "content": "Buy milk."},
        {"role": "user", "content": "Anything else?"},
    ]
    second = ask(client, messages=follow_up, **fields)
    assert reply(second, stream) == "Nothing."
    assert len(seen) == 3
    assert seen[2]["messages"][1]["content"] == (
        f"What does the note say?\n{seen_as('image 1', NPU_READING)}"
    )
    assert "on its own first:" not in second.text


def test_each_image_is_read_for_the_message_it_came_with(serve) -> None:
    seen: list[dict] = []
    replies = in_turn(
        step("A cat."), step("A dog."), answer_step("Pets."),  # fmt: skip
        step("Grey fur."), answer_step("Grey."),
        answer_step("Yes."),
    )  # fmt: skip
    client = serve(lemonade(replies, seen))
    cat, dog = image_part(), image_part(jpeg(32, 32), "image/jpeg")
    # The same image twice in a message is read once.
    first = {
        "role": "user",
        "content": [
            {"type": "text", "text": "This:"}, cat,
            {"type": "text", "text": "and these:"}, dog, cat,
        ],
    }  # fmt: skip
    ask(client, model=NPU, messages=[first])
    assert len(seen) == 3
    assert [m["messages"][1]["content"][0] for m in seen[:2]] == [cat, dog]
    assert seen[2]["messages"][0]["content"] == "\n".join(
        [
            "This:", seen_as("image 1", "A cat."), "and these:",
            seen_as("image 2", "A dog."), seen_as("image 3", "A cat."),
        ]
    )  # fmt: skip

    # A new question about an image read before is a reading of its own.
    ask(client, model=NPU, messages=[asked("What colour is it?", cat)])
    assert len(seen) == 5
    assert seen[4]["messages"][0]["content"].endswith(seen_as("image 1", "Grey fur."))

    # In the editor's own agent loop the newest message is a tool's result.
    # The question before it has been read for, though its text may come back
    # changed, as a time or a list of files in it would be.
    looping = [
        asked("At 9:42: what colour is it?", cat),
        *MADE_CALL,
    ]
    ask(client, model=NPU, messages=looping)
    assert len(seen) == 6
    assert seen[5]["messages"][0]["content"].endswith(seen_as("image 1", "Grey fur."))


def in_pieces(question: str, *images: dict[str, Any]) -> list[dict[str, Any]]:
    """The user's message as VS Code 1.151.1 sends one with images: its
    Custom Endpoint makes a user message of each part, and its extension's
    prompt puts what is attached first and the question last."""
    return [
        {"role": "user", "content": "<attachments>"},
        *({"role": "user", "content": [image]} for image in images),
        {
            "role": "user",
            "content": f"</attachments>\n<userRequest>\n{question}\n</userRequest>",
        },
    ]


def by_the_agent_host(question: str, *images: dict[str, Any]) -> list[dict[str, Any]]:
    """The same from VS Code's agent host, where new chats start: the time and
    the question first, and each image after a line that names it. It keeps no
    reply for a message that was refused or stopped."""
    stamp = "<current_datetime>2026-12-23T12:30:00-05:00</current_datetime>"
    text = f"{stamp}\n\n{question}"
    pieces: list[dict[str, Any]] = []
    for image in images:
        text += 'Attached image "Pasted Image" (the image is included inline below)'
        pieces.append({"role": "user", "content": text})
        pieces.append({"role": "user", "content": [image]})
        text = ""
    return pieces or [{"role": "user", "content": text}]


def test_a_message_sent_in_pieces_is_put_back_together() -> None:
    cat, dog = image_part(), image_part(jpeg(32, 32), "image/jpeg")
    before, after = (
        {"type": "text", "text": message["content"]} for message in in_pieces("What?")
    )
    system = {"role": "system", "content": "You help."}
    answer = {"role": "assistant", "content": "Pets."}
    later = {"role": "user", "content": "And now?"}
    assert rejoined([system, *in_pieces("What?", cat, dog), later]) == [
        system,
        {"role": "user", "content": [before, cat, dog, after]},
        later,  # a question of its own, asked after a reply was stopped
    ]
    # With the image last, and with an answer between two messages. With the
    # image first, as an earlier message has it in VS Code's old Ask mode.
    text = {"role": "user", "content": "What?"}
    alone = {"role": "user", "content": [cat]}
    assert rejoined([alone, text, later]) == [
        {"role": "user", "content": [cat, {"type": "text", "text": "What?"}]},
        later,
    ]
    assert rejoined([text, alone, answer, alone]) == [
        {"role": "user", "content": [{"type": "text", "text": "What?"}, cat]},
        answer,
        alone,
    ]
    # Whole messages stay as they are.
    whole = [asked("What?", cat), asked("And?", dog), later, answer, later]
    assert rejoined(whole) == whole
    shown = {"role": "tool", "tool_call_id": "a", "content": [cat]}
    assert rejoined([later, answer, shown, alone]) == [later, answer, shown, alone]


AND_NOW = "<current_datetime>9:42</current_datetime>\n\nAnd now?"


@pytest.mark.parametrize(
    "following",
    [
        AND_NOW,
        # With text selected in the editor, that comes before the time.
        f"<ide_selection>\nx = 1\n</ide_selection>\n\n{AND_NOW}",
        # Typed while a request that failed is made again.
        "Never mind.",
        # /compact
        "Please create a detailed summary of the conversation so far.",
    ],
    ids=["next", "selection", "typed-meanwhile", "compact"],
)
def test_the_agent_hosts_next_message_is_one_of_its_own(following: str) -> None:
    """It keeps no reply for a message that was stopped or refused, so the
    next one comes right after that one's image. What each begins with is
    from its own code, 1.151.1."""
    cat, dog = image_part(), image_part(jpeg(32, 32), "image/jpeg")
    pasted = '<attachment mimeType="text/plain" name="Pasted">\nPets.\n</attachment>'
    first = [
        *by_the_agent_host("Pets?", cat, dog),
        {"role": "user", "content": pasted},
    ]
    whole = [
        {"type": "text", "text": first[0]["content"]},
        cat,
        {"type": "text", "text": first[2]["content"]},
        dog,
        {"type": "text", "text": pasted},
    ]
    assert rejoined(first) == [{"role": "user", "content": whole}]
    text = {"role": "user", "content": following}
    alone = {"role": "user", "content": [cat]}
    assert rejoined([*first[:-1], text]) == [
        {"role": "user", "content": whole[:-1]},
        text,
    ]
    assert rejoined([*first[:-1], text, alone]) == [
        {"role": "user", "content": whole[:-1]},
        {"role": "user", "content": [{"type": "text", "text": following}, cat]},
    ]


def test_an_image_sent_in_pieces_is_read_for_its_question(serve) -> None:
    seen: list[dict] = []
    replies = [
        httpx.Response(200, content=step("The button is blue.")),
        httpx.Response(200, content=answer_step("Blue.")),
        httpx.Response(200, content=step("Error 0x80070005.")),
        httpx.Response(500, json={"error": {"message": "no memory"}}),
        httpx.Response(200, content=answer_step("0x80070005.")),
    ]
    client = serve(lemonade(lambda request: replies.pop(0), seen))
    chat = in_pieces("What colour is the button?", image_part())
    ask(client, model=NPU, messages=chat)
    reading = seen[0]["messages"]
    assert reading[0]["content"] == images.READ_APART_PROMPT
    assert "What colour is the button?" in reading[1]["content"][1]["text"]
    seen_first = seen_as("image 1", "The button is blue.")
    assert seen[1]["messages"] == [
        {
            "role": "user",
            "content": f"<attachments>\n{seen_first}\n</attachments>\n<userRequest>\n"
            "What colour is the button?\n</userRequest>",
        }
    ]

    # Another question about the same image is read for, too.
    chat += [
        {"role": "assistant", "content": "Blue."},
        *in_pieces("Which error does it show?", image_part()),
    ]
    assert ask(client, model=NPU, messages=chat).status_code == 502
    assert len(seen) == 4
    assert "Which error does it show?" in seen[2]["messages"][1]["content"][1]["text"]
    # The answer to that one failed. What was read for it is still good.
    chat += [{"role": "user", "content": "Just the code."}]
    ask(client, model=NPU, messages=chat)
    assert len(seen) == 5
    first, _, second, last = seen[4]["messages"]
    assert seen_first in first["content"]
    assert seen_as("image 2", "Error 0x80070005.") in second["content"]
    assert last == {"role": "user", "content": "Just the code."}


def test_the_agent_hosts_next_message_does_not_read_the_image_again(serve) -> None:
    """A reply that failed or was stopped leaves the image's message right
    before the next one, and joined to it the image was read for both."""
    seen: list[dict] = []
    replies = [
        httpx.Response(200, content=step("Error 0x80070005.")),
        httpx.Response(500, json={"error": {"message": "no memory"}}),
        httpx.Response(200, content=answer_step("0x80070005.")),
    ]
    client = serve(lemonade(lambda request: replies.pop(0), seen))
    chat = by_the_agent_host("Which error does it show?", image_part())
    assert ask(client, model=NPU, messages=chat).status_code == 502
    reading = seen[0]["messages"][1]["content"][1]["text"]
    assert reading.startswith("The message: Which error does it show?")
    chat += by_the_agent_host("Just the code.")
    ask(client, model=NPU, messages=chat)
    assert len(seen) == 3
    first, last = seen[2]["messages"]
    assert first["content"].endswith(seen_as("image 1", "Error 0x80070005."))
    assert last == chat[-1]


def test_the_agent_takes_the_message_after_a_refused_image(
    serve, tmp_path: Path
) -> None:
    """The user can only send another image, as the error says to. The refused
    one stays in the chat, with no reply, and must not be refused again."""
    seen: list[dict] = []
    settings = agent_settings(tmp_path)
    settings.model = GGUF
    replies = in_turn(step("A cat."), step("Hello."))
    client = serve(lemonade(replies, seen, listing(GGUF_ENTRY)), settings=settings)
    bad = image_part(webp(b"VP8L", 64, 48), "image/webp")
    refused = by_the_agent_host("What is this?", bad)
    assert ask_agent(client, messages=refused).status_code == 400
    good = [*refused, *by_the_agent_host("And as a PNG?", image_part())]
    assert said(ask_agent(client, messages=good)) == "A cat."
    request = seen[0]["messages"][-1]["content"]
    assert [part for part in request if part["type"] == "image_url"] == [image_part()]
    assert "And as a PNG?" in request[-1]["text"]
    assert "What is this?" not in request[-1]["text"]
    hello = [*refused, *by_the_agent_host("Never mind. Say hello.")]
    assert said(ask_agent(client, messages=hello)) == "Hello."


@pytest.mark.parametrize("pieces", [in_pieces, by_the_agent_host])
@pytest.mark.parametrize("model", ["Qwen3.5-4B-NPU", "hearth-agent"])
def test_an_image_in_pieces_that_cannot_be_read_gets_a_400(
    serve,
    tmp_path: Path,
    model: str,
    pieces: Callable[..., list[dict[str, Any]]],
) -> None:
    seen: list[dict] = []
    client = serve(lemonade(step("No."), seen), settings=agent_settings(tmp_path))
    link = {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}
    response = ask(client, model=model, messages=pieces("What is this?", link))
    assert response.status_code == 400
    assert response.json()["error"]["message"].startswith("image 1 is not a data: URL")
    assert seen == []


@pytest.mark.parametrize("pieces", [in_pieces, by_the_agent_host])
@pytest.mark.parametrize("sent_back", [True, False], ids=["image", "no-image"])
def test_the_agent_gets_an_image_sent_in_pieces(
    serve,
    tmp_path: Path,
    sent_back: bool,
    pieces: Callable[..., list[dict[str, Any]]],
) -> None:
    """The image was in no message that the agent took for the request, so it
    answered without it, and nobody was told (#306)."""
    seen: list[dict] = []
    log: list[str] = []
    settings = agent_settings(tmp_path)
    settings.model = NPU
    replies = in_turn(read_on_its_own(), answer_step("Milk."), answer_step("No."))
    client = serve(lemonade(replies, seen), log, settings)
    question = pieces("What does the note say?", image_part())
    first = said(ask_agent(client, messages=question))
    assert first == f"{READING_NOTICE}\n\nMilk."
    assert "What does the note say?" in seen[0]["messages"][1]["content"][1]["text"]
    user = seen[1]["messages"][1]
    assert user["content"].endswith(seen_as("image 1", NPU_READING))
    assert "What does the note say?" in user["content"]

    # The next message carries on the same run, and nothing is read again.
    follow_up = [
        *(m for m in question if sent_back or isinstance(m["content"], str)),
        {"role": "assistant", "content": first},
        {"role": "user", "content": "Anything else?"},
    ]
    assert said(ask_agent(client, messages=follow_up)) == "No."
    assert len(seen) == 3
    assert agent_log(log)[-1].endswith("carrying on the conversation")


def test_an_image_the_npu_model_cannot_take_gets_a_400(serve) -> None:
    seen: list[dict] = []
    client = serve(lemonade(step("No."), seen))
    link = {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}
    question = asked("What are these?", image_part(), link)
    response = ask(client, model=NPU, stream=True, messages=[question])
    assert response.status_code == 400
    error = response.json()["error"]["message"]
    assert error.startswith("image 2 is not a data: URL.")
    assert seen == [], "the first image was not read either"


@pytest.mark.parametrize("answer", [[], [{"role": "assistant", "content": "A cat."}]])
def test_an_image_that_was_refused_does_not_block_the_rest_of_the_chat(
    serve, answer: list[dict[str, Any]]
) -> None:
    """The editor sends the whole chat again, and the user can take nothing
    back. Another model may have taken the image, too."""
    seen: list[dict] = []
    replies = in_turn(answer_step("Hello."), read_on_its_own(), answer_step("Milk."))
    client = serve(lemonade(replies, seen))
    link = {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}
    refused = asked("What is this?", link)
    hello = {"role": "user", "content": "Never mind. Say hello."}
    response = ask(client, model=NPU, messages=[refused, *answer, hello])
    assert reply(response, False) == "Hello."
    assert seen[0]["messages"][0]["content"] == "What is this?\n[image: image 1]"
    # The next image keeps its own number.
    note = asked("And this?", image_part())
    ask(client, model=NPU, messages=[refused, *answer, note])
    assert seen[2]["messages"][-1]["content"] == (
        f"And this?\n{seen_as('image 2', NPU_READING)}"
    )


def test_a_question_that_was_not_answered_is_read_for_again(serve) -> None:
    """Its reading failed, or the user stopped it. What was read in the same
    image for the question before may not hold what this one asks."""
    seen: list[dict] = []
    replies = [
        httpx.Response(200, content=step("The button is blue.")),
        httpx.Response(200, content=answer_step("Blue.")),
        httpx.Response(500, json={"error": {"message": "no memory"}}),
        httpx.Response(200, content=step("Error 0x80070005.")),
        httpx.Response(200, content=answer_step("0x80070005.")),
        httpx.Response(200, content=answer_step("You're welcome.")),
    ]
    client = serve(lemonade(lambda request: replies.pop(0), seen))
    chat = [asked("What colour is the button?", image_part())]
    ask(client, model=NPU, messages=chat)
    chat += [
        {"role": "assistant", "content": "Blue."},
        asked("Which error does it show?", image_part()),
    ]
    assert ask(client, model=NPU, messages=chat).status_code == 502
    # An editor may leave an empty reply where the user stopped one.
    chat += [
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "Just the code."},
    ]
    ask(client, model=NPU, messages=chat)
    assert len(seen) == 5
    first, second = (seen[4]["messages"][at]["content"] for at in (0, 2))
    assert first.endswith(seen_as("image 1", "The button is blue."))
    assert second.endswith(seen_as("image 2", "Error 0x80070005."))
    # Answered now, neither is read again.
    chat += [
        {"role": "assistant", "content": "0x80070005."},
        {"role": "user", "content": "Thanks."},
    ]
    ask(client, model=NPU, messages=chat)
    assert len(seen) == 6


def test_an_image_for_another_model_goes_as_the_editor_sent_it(serve) -> None:
    seen: list[dict] = []
    client = serve(lemonade(step("A square."), seen))
    question = asked("What is this?", image_part())
    ask(client, model="Qwen3.5-4B-GGUF", messages=[question])
    assert [request["messages"] for request in seen] == [[question]]


def test_a_reading_cut_off_by_the_token_limit_says_so(serve) -> None:
    cut_off = sse(delta(content="The user wants"), delta(finish_reason="length"))
    seen: list[dict] = []
    replies = in_turn(cut_off, answer_step("I can't say."), answer_step("Sorry."))
    client = serve(lemonade(replies, seen))
    question = asked("What is this?", image_part())
    chunks = events(ask(client, model=NPU, stream=True, messages=[question]))
    limit = f"{Settings().max_tokens:,}"
    assert (
        f"The user wants\n\n(The reading of image 1 stopped at the limit of {limit} "
        "tokens, before it was done.)\n\nI have the reading."
    ) in "".join(deltas(chunks, "reasoning_content"))
    assert seen[1]["messages"][0]["content"] == (
        "What is this?\n[image: image 1. You read it on its own first, and saw:\n"
        "(nothing: the reading stopped at the token limit before it began)\n]"
    )
    # Asking again would get the same reply.
    ask(client, model=NPU, messages=[question])
    assert len(seen) == 3


def test_a_reading_cut_off_is_made_again_where_it_can_differ(serve) -> None:
    """At a temperature above 0, for the question asked again. A later message
    does not wait for the image to be read once more."""
    cut_off = sse(delta(content="The user wants"), delta(finish_reason="length"))
    seen: list[dict] = []
    replies = in_turn(
        cut_off, answer_step("I can't say."),
        cut_off, answer_step("Sorry."),
        answer_step("Bye."), answer_step("Hello."), answer_step("Done."),
        read_on_its_own(), answer_step("Milk."), answer_step("Milk."),
    )  # fmt: skip
    settings = Settings(base_url="http://lemonade.test/v1", temperature=0.7)
    client = serve(lemonade(replies, seen), settings=settings)
    question = asked("What is this?", image_part())
    ask(client, model=NPU, messages=[question])
    ask(client, model=NPU, messages=[question])
    assert len(seen) == 4
    never_mind = {"role": "user", "content": "Never mind."}
    answered = [question, {"role": "assistant", "content": "Sorry."}, never_mind]
    ask(client, model=NPU, messages=answered)
    ask(client, model=NPU, messages=[question, never_mind])  # its answer failed
    ask(client, model=NPU, messages=[question, *MADE_CALL])
    assert len(seen) == 7
    ask(client, model=NPU, messages=[question])
    ask(client, model=NPU, messages=[question])
    assert len(seen) == 10, "a whole reading is used again"


def test_the_token_the_npu_repeats_is_left_out_of_a_reading(serve) -> None:
    seen: list[dict] = []
    client = serve(lemonade(in_turn(QWEN35_ANSWER_STREAM, answer_step("OK.")), seen))
    ask(client, model=NPU, messages=[asked("What is this?", image_part())])
    assert seen[1]["messages"][0]["content"].endswith(
        seen_as("image 1", "It listens on 8417.")
    )


def test_a_reading_that_failed_is_not_kept(serve) -> None:
    seen: list[dict] = []
    replies = [
        httpx.Response(500, json={"error": {"message": "no memory"}}),
        httpx.Response(200, content=read_on_its_own()),
        httpx.Response(200, content=answer_step("Buy milk.")),
    ]
    client = serve(lemonade(lambda request: replies.pop(0), seen))
    question = asked("What is this?", image_part())
    failed = ask(client, model=NPU, messages=[question])
    assert failed.status_code == 502 and "no memory" in failed.text
    assert len(seen) == 1
    again = ask(client, model=NPU, messages=[question])
    assert reply(again, False) == "Buy milk."
    assert len(seen) == 3


def test_stopping_a_reading_stops_lemonade_and_keeps_nothing(serve) -> None:
    sent = {"chunks": 0}

    def endless() -> Iterator[bytes]:
        yield sse(delta(content="A long"))
        while sent["chunks"] < 2000:
            sent["chunks"] += 1
            time.sleep(0.005)
            yield sse(delta(content=f"{sent['chunks']} "))

    replies: list[Any] = [endless(), read_on_its_own(), answer_step("Buy milk.")]
    seen: list[dict] = []
    log: list[str] = []
    client = serve(
        lemonade(lambda request: httpx.Response(200, content=replies.pop(0)), seen), log
    )
    host, port = client.base_url.host, client.base_url.port
    assert port is not None
    question = asked("What is this?", image_part())
    # Not streamed, so only the check for a closed connection can tell.
    request = json.dumps({"model": NPU, "messages": [question]}).encode()
    with socket.create_connection((host, port)) as editor:
        editor.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Length: %d\r\n\r\n%b" % (len(request), request)
        )
        assert wait_for(lambda: sent["chunks"] >= 5)
    assert wait_for(lambda: log)
    assert log == ["  the client stopped the reply"]
    assert sent["chunks"] < 2000 and len(seen) == 1

    ask(client, model=NPU, messages=[question])
    assert len(seen) == 3, "the image is read again, from the start"


def test_only_the_latest_readings_are_kept() -> None:
    readings = Readings(limit=2)
    cat, dog = {"data": "Y2F0"}, {"data": "ZG9n"}
    readings.keep(NPU, cat, "what?", {"read": "a cat"})
    readings.keep(NPU, dog, "what?", {"read": "a dog"})
    assert readings.find(NPU, cat, "what?", new=True) == {"read": "a cat"}
    readings.keep(NPU, cat, "colour?", {"read": "grey"})
    assert readings.find(NPU, dog, "what?", new=False) is None, "used longest ago"
    # A new message needs a reading for its own text. An old one takes its
    # own, or else the latest of that image.
    assert readings.find(NPU, cat, "size?", new=True) is None
    assert readings.find(NPU, cat, "what?", new=False) == {"read": "a cat"}
    assert readings.find(NPU, cat, "size?", new=False) == {"read": "a cat"}
    assert readings.find("another-NPU", cat, "what?", new=False) is None


def test_a_reading_is_kept_for_a_message_with_half_an_emoji() -> None:
    # An editor that cuts a text short can cut an emoji in two. The message is
    # in every later request, and each of them failed (#395).
    readings, cat = Readings(), {"data": "Y2F0"}
    readings.keep(NPU, cat, "what? \ud83d", {"read": "a cat"})
    assert readings.find(NPU, cat, "what? \ud83d", new=True) == {"read": "a cat"}
    assert readings.find(NPU, cat, "what?", new=True) is None


def test_stopping_the_agent_stops_lemonade(serve, tmp_path: Path) -> None:
    sent = {"chunks": 0}

    def endless(request: httpx.Request) -> httpx.Response:
        def body() -> Iterator[bytes]:
            yield sse(delta(content="<tool_call>"))
            while sent["chunks"] < 2000:
                sent["chunks"] += 1
                time.sleep(0.005)
                yield sse(delta(content=f"{sent['chunks']} "))

        return httpx.Response(200, content=body())

    log: list[str] = []
    client = serve(lemonade(endless), log, agent_settings(tmp_path), cwd=tmp_path)
    host, port = client.base_url.host, client.base_url.port
    assert port is not None
    request = json.dumps(
        {
            "model": "hearth-agent",
            "stream": True,
            "messages": [{"role": "user", "content": "go"}],
        }
    ).encode()
    with socket.create_connection((host, port)) as editor:
        editor.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Length: %d\r\n\r\n%b" % (len(request), request)
        )
        assert wait_for(lambda: sent["chunks"] >= 5)

    assert wait_for(lambda: log)
    assert log == ["  the client stopped the reply"]
    stopped_at = sent["chunks"]
    time.sleep(0.1)
    assert sent["chunks"] == stopped_at < 2000


def test_a_reply_nobody_waits_for_runs_no_more_tools(serve, tmp_path: Path) -> None:
    # Not streamed, so nothing is written that would show the editor has gone.
    calls = [
        {"index": 0, "id": "a", "function": {"name": "bash"}},
        {"index": 1, "id": "b", "function": {"name": "write_file"}},
    ]
    calls[0]["function"]["arguments"] = json.dumps({"command": "sleep 0.3"})  # type: ignore[index]
    calls[1]["function"]["arguments"] = json.dumps(  # type: ignore[index]
        {"path": "late.txt", "content": "written for nobody"}
    )
    two_calls = sse(delta(tool_calls=calls), delta(finish_reason="stop"), "[DONE]")
    seen: list[dict] = []
    log: list[str] = []
    client = serve(
        lemonade(two_calls, seen),
        log,
        agent_settings(tmp_path, permission_mode="auto"),
        cwd=tmp_path,
    )
    host, port = client.base_url.host, client.base_url.port
    assert port is not None
    request = json.dumps(
        {"model": "hearth-agent", "messages": [{"role": "user", "content": "go"}]}
    ).encode()
    with socket.create_connection((host, port)) as editor:
        editor.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Length: %d\r\n\r\n%b" % (len(request), request)
        )
        assert wait_for(lambda: seen)  # the model has answered: the tools run next

    # On a busy Windows machine bash alone can take over 5 s to start.
    assert wait_for(lambda: log, 30)
    assert log == ["  the client stopped the reply"]
    time.sleep(0.4)  # longer than the first call takes
    assert not (tmp_path / "late.txt").exists()
    assert len(seen) == 1  # and the model was not asked again


def test_a_lemonade_error_ends_the_agent_reply(serve, tmp_path: Path) -> None:
    def fails_second(request: httpx.Request) -> httpx.Response:
        if len(json.loads(request.content)["messages"]) > 2:
            return httpx.Response(500, json={"error": {"message": "NPU fell over"}})
        return httpx.Response(200, content=step("One.", ("glob", {"pattern": "*"})))

    client = serve(
        lemonade(fails_second), settings=agent_settings(tmp_path), cwd=tmp_path
    )
    chunks = events(ask_agent(client))
    assert "".join(deltas(chunks[:-1], "content")).startswith("One.\n\n> ● **glob**")
    assert "NPU fell over" in chunks[-1]["error"]["message"]


# -- reminders (#397) ---------------------------------------------------------------

# Parts of what VS Code 1.151.1 sends: the system prompt of a chat in its agent
# host, and the user's words as the agent host and its own chat send them.
CHAT_PROMPT = {
    "role": "system",
    "content": "You are an AI assistant using Copilot SDK in VS Code. You help users "
    "with software engineering tasks.",
}
STAMP = "<current_datetime>2026-12-23T12:49:57.529-05:00</current_datetime>\n\n"


def by_the_host(text: str) -> dict[str, Any]:
    return {"role": "user", "content": f"{STAMP}{text}"}


def by_the_extension(text: str) -> dict[str, Any]:
    context = "<context>\nThe current date is 2026-12-23.\n</context>\n"
    return {
        "role": "user",
        "content": f"{context}<userRequest>\n{text}\n</userRequest>",
    }


def remind(settings: Settings, text: str, minutes: float, every: str = "") -> bytes:
    """Set a reminder due so many minutes from now; returns the file."""
    at = reminders.now()
    due = at + timedelta(minutes=minutes)
    repeat = None
    if every:
        repeat = reminders.parse_repeat(f"{every} at {due:%H:%M}")
        due = due.replace(second=0, microsecond=0)
    reminders.add(settings.reminders_path, text, due, "", at, repeat)
    return settings.reminders_path.read_bytes()


def still_set(settings: Settings) -> list[str]:
    return [r.text for r in reminders.pending(settings.reminders_path)]


@pytest.mark.parametrize("mode", ["readonly", "auto"])
@pytest.mark.parametrize("written", [by_the_host, by_the_extension])
def test_a_due_reminder_shows_below_the_agents_reply(
    serve, tmp_path: Path, mode: str, written: Callable[[str], dict[str, Any]]
) -> None:
    settings = agent_settings(tmp_path, permission_mode=mode)
    remind(settings, "stretch", 0)
    remind(settings, "feed the `cat`", -180)
    remind(settings, "later", 60)
    seen: list[dict] = []
    log: list[str] = []
    replies = in_turn(step("Hello."), step("Bye."))
    client = serve(lemonade(replies, seen), log, settings, cwd=tmp_path)
    question = [CHAT_PROMPT, written("Hi.")]

    first = said(ask_agent(client, messages=question))
    text, late, now = first.split("\n\n")
    assert text == "Hello."
    assert late.startswith("> **Reminder:** `feed the 'cat' (due ")
    assert now == "> **Reminder:** `stretch`"
    assert still_set(settings) == ["later"]

    # It comes back as part of the reply, and the model does not read it as its
    # own words. The run is carried on all the same.
    echo = {"role": "assistant", "content": first}
    second = said(ask_agent(client, messages=[*question, echo, written("Bye.")]))
    assert second == "Bye."
    assert seen[1]["messages"][2] == {"role": "assistant", "content": "Hello."}
    assert "stretch" not in json.dumps(seen[1]["messages"])
    assert agent_log(log)[1].endswith("carrying on the conversation")


def test_a_message_that_ends_in_an_image_shows_a_reminder_too(
    serve, tmp_path: Path
) -> None:
    # The agent host sends the image after the question, without the time.
    settings = agent_settings(tmp_path)
    remind(settings, "stretch", 0)
    client = serve(lemonade(step("A cat.")), settings=settings, cwd=tmp_path)
    question = [CHAT_PROMPT, *by_the_agent_host("What is this?", image_part())]
    assert "<current_datetime>" not in json.dumps(question[-1])
    shown = said(ask_agent(client, messages=question))
    assert shown.endswith("> **Reminder:** `stretch`")
    assert still_set(settings) == []


@pytest.mark.parametrize(
    "broken",
    [
        {"version": "1.0"},
        {
            "version": 1,
            "reminders": [{"id": 1, "text": "x", "due": "0001-01-01T09:00"}],
        },
    ],
    ids=["version", "date"],
)
def test_an_odd_reminders_file_does_not_end_the_reply_with_an_error(
    broken: dict[str, Any], serve, tmp_path: Path
) -> None:
    # Written by hand. The answer is whole by then, and VS Code showed an error.
    settings = agent_settings(tmp_path)
    settings.home.mkdir()
    settings.reminders_path.write_text(json.dumps(broken), encoding="utf-8")
    client = serve(lemonade(step("Hello.")), settings=settings, cwd=tmp_path)
    response = ask_agent(client, messages=[CHAT_PROMPT, by_the_host("Hi.")])
    assert said(response).startswith("Hello.")
    assert '"finish_reason":"stop"' in response.text.replace(" ", "")
    assert response.text.rstrip().endswith("[DONE]")


def test_a_repeating_reminder_goes_on_after_it_shows_in_the_editor(
    serve, tmp_path: Path
) -> None:
    settings = agent_settings(tmp_path)
    remind(settings, "standup", 0, every="every day")
    client = serve(lemonade(step("Hello.")), settings=settings, cwd=tmp_path)
    question = [CHAT_PROMPT, by_the_host("Hi.")]
    shown = [said(ask_agent(client, messages=question)) for _ in range(2)]
    assert shown == ["Hello.\n\n> **Reminder:** `standup`", "Hello."]
    [left] = reminders.pending(settings.reminders_path)
    assert left.due > reminders.now() and left.repeat is not None


@pytest.mark.parametrize(
    "request_fields",
    [
        # A title for the chat, as the agent host asks for one (recorded), and
        # as the extension does.
        {
            "messages": [
                {"role": "system", "content": "You are an expert in crafting titles."},
                by_the_host(
                    "Please write a brief title for the following request: Why does "
                    "it say that it is using Copilot SDK in VS Code?"
                ),
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are an expert in crafting titles."},
                {"role": "user", "content": "Please write a brief title for: Hi."},
            ]
        },
        # A summary of a long chat, whose own messages have the marks (recorded).
        {
            "messages": [
                CHAT_PROMPT,
                by_the_host("Hi."),
                {"role": "assistant", "content": "Hello."},
                {"role": "user", "content": "Please create a detailed summary of ..."},
            ]
        },
        {
            "messages": [
                by_the_extension("Hi."),
                {"role": "assistant", "content": "Hello."},
                {
                    "role": "user",
                    "content": "Summarize the conversation history so far",
                },
            ]
        },
        # A script, which may show the reply to nobody.
        {"messages": [{"role": "user", "content": "Hi."}]},
        {"messages": [CHAT_PROMPT, by_the_host("Hi.")], "stream": False},
        # Another model, which the editor chats with itself.
        {"messages": [CHAT_PROMPT, by_the_host("Hi.")], "model": AGENT},
    ],
    ids=["host-title", "title", "host-summary", "summary", "script", "whole", "model"],
)
def test_a_reply_that_may_be_shown_to_nobody_takes_no_reminder(
    serve, tmp_path: Path, request_fields: dict[str, Any]
) -> None:
    settings = agent_settings(tmp_path)
    before = remind(settings, "stretch", -5)
    client = serve(lemonade(step("Hello.")), settings=settings, cwd=tmp_path)
    response = ask_agent(client, **request_fields)
    assert reply(response, request_fields.get("stream", True)) == "Hello."
    assert settings.reminders_path.read_bytes() == before


@pytest.mark.parametrize("gone", ["before", "taken", "written"])
def test_an_editor_that_has_gone_uses_up_no_reminder(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    settings = agent_settings(tmp_path)
    remind(settings, "stretch", -5)
    remind(settings, "standup", 0, every="every day")
    before = json.loads(settings.reminders_path.read_text(encoding="utf-8"))
    log: list[str] = []
    client = serve(lemonade(step("Hello.")), log, settings, cwd=tmp_path)
    request = json.dumps(
        {
            "model": "hearth-agent",
            "stream": True,
            "messages": [CHAT_PROMPT, by_the_host("Hi.")],
        }
    ).encode()
    taken: list[int] = []
    keep, take_due, write = Sessions.keep, reminders.take_due, Transcript.reminder
    with socket.create_connection(
        (client.base_url.host, client.base_url.port)
    ) as editor:

        def leave() -> None:
            # All read: left unread, it would make the next write fail at once.
            got = b""
            while b"Hello." not in got:
                got += editor.recv(4096)
            editor.close()
            time.sleep(0.05)

        def keep_and_leave(*args: Any) -> None:
            keep(*args)
            if gone == "before":
                leave()

        def take_and_leave(*args: Any) -> list[reminders.Reminder]:
            due = take_due(*args)
            taken.append(len(due))
            if gone == "taken":
                leave()
            return due

        def write_and_leave(*args: Any) -> None:
            write(*args)
            if gone == "written":
                leave()

        monkeypatch.setattr(Sessions, "keep", keep_and_leave)
        monkeypatch.setattr(reminders, "take_due", take_and_leave)
        monkeypatch.setattr(Transcript, "reminder", write_and_leave)
        editor.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Length: %d\r\n\r\n%b" % (len(request), request)
        )
        assert wait_for(lambda: "  the client stopped the reply" in log)
    assert taken == ([] if gone == "before" else [2])
    assert not [line for line in log if "Reminders:" in line]  # it is no error
    # As they were, also for the watcher, and the repeat only once.
    after = json.loads(settings.reminders_path.read_text(encoding="utf-8"))
    entries = sorted(after["reminders"], key=lambda entry: entry["id"])
    assert entries == before["reminders"]


def test_the_chat_says_when_the_reminders_cannot_be_read(serve, tmp_path: Path) -> None:
    settings = agent_settings(tmp_path)
    settings.home.mkdir()
    settings.reminders_path.write_text("{", encoding="utf-8")
    log: list[str] = []
    client = serve(lemonade(step("Hello.")), log, settings, cwd=tmp_path)
    shown = said(ask_agent(client, messages=[CHAT_PROMPT, by_the_host("Hi.")]))
    assert shown.startswith("Hello.\n\n> **Reminders:** `")
    assert "is not valid JSON" in shown
    assert turn_text("assistant", shown) == "Hello."
    assert any("is not valid JSON" in line for line in log)


def test_the_remind_tool_tells_the_editors_agent_where_it_shows(
    serve, tmp_path: Path
) -> None:
    settings = agent_settings(tmp_path, permission_mode="auto")
    seen: list[dict] = []
    call = ("remind", {"when": "in 20 minutes", "text": "stretch"})
    replies = in_turn(step("", call), step("Done."))
    client = serve(lemonade(replies, seen), settings=settings, cwd=tmp_path)
    shown = said(ask_agent(client))
    answer = seen[1]["messages"][-1]["content"]
    assert answer.endswith(f"(in 20 minutes): stretch\n{WHERE_IT_SHOWS}")
    # The user reads it too, whole, whatever the model says of it, and it does
    # not come back as the model's own words.
    assert shown.endswith(f"stretch`  \n> ⎿ `{WHERE_IT_SHOWS}`  \n\nDone.")
    assert turn_text("assistant", shown) == "Done."
    assert still_set(settings) == ["stretch"]


def test_a_reminder_below_step_lines_is_a_quote_of_its_own() -> None:
    page, out = transcript()
    page.text("Let me look.")
    page.tool_start("write_file", "a.txt")
    page.tool_end("write_file", "Not done.", ok=False)
    page.refused = True
    page.end_message()
    page.finish("")
    page.reminder("call ![the](https://example.com/x)\ndentist")
    shown = "".join(out)
    assert shown.endswith(
        f"> {READ_ONLY_NOTE}\n\n"
        "> **Reminder:** `call ![the](https://example.com/x) dentist`"
    )
    assert turn_text("assistant", shown) == "Let me look."
    # The model's own words stay, also one in the same form further up.
    for own in (
        "> **Reminder:** buy milk",
        "Put this in the README:\n\n> **Reminder:** `npm run build`\n\nThen commit.",
    ):
        assert turn_text("assistant", own) == own
        below = f"{own}\n\n> **Reminder:** `tea`\n\n> **Reminder:** `stretch`"
        assert turn_text("assistant", below) == own


def transcript() -> tuple[Transcript, list[str]]:
    out: list[str] = []
    return Transcript(out.append, lambda thinking: None), out


def test_transcript_keeps_tool_output_from_being_read_as_markdown() -> None:
    page, out = transcript()
    page.tool_start("bash", "echo `date`   &&\n  ls " + "x" * 200)
    page.tool_end("bash", "![img](http://x/?`leak`)\n" + "y\n" * 3, ok=True)
    page.tool_start("todo_write", "")
    page.tool_end("todo_write", "", ok=True)
    page.tool_end("nope", "Error: there is no tool named 'nope'.", ok=False)
    lines = "".join(out).splitlines()
    assert lines[0] == "> ● **bash** `echo 'date' && ls " + "x" * 79 + "...`  "
    assert lines[1] == "> ⎿ `![img](http://x/?'leak')` (+3 lines)  "
    assert lines[2:4] == ["> ● **todo_write**  ", "> ⎿  "]
    assert lines[4] == "> ✗ `Error: there is no tool named 'nope'.`  "


def test_transcript_knows_a_held_call_by_its_refusal_whatever_its_name() -> None:
    # The refusal names the held call before the tool that brought the text
    # in (#346), so the note at the end of the reply goes by its shape.
    for call, outside in [
        ("mail_forward_email", "mail_read_email"),
        ("ha_HassTurnOn", "gmail-2_get_thread"),
    ]:
        page, _ = transcript()
        refusal = OUTSIDE_NO_WAY_TO_ASK.format(call=call, tool=outside)
        page.tool_failed(ToolCall("c1", call, {}), "denied", refusal)
        assert (page.held, page.refused) == (True, False)
    for kind, error in [
        ("denied", NO_WAY_TO_ASK),
        ("denied", READ_ONLY_REFUSAL),
        ("denied", "Not done: the user declined this action."),
        ("error", OUTSIDE_NO_WAY_TO_ASK.format(call="x", tool="y")),
    ]:
        page, _ = transcript()
        page.tool_failed(ToolCall("c1", "x", {}), kind, error)
        assert not page.held


def test_transcript_shows_each_fact_taken_out_of_memory() -> None:
    # The editor's chat runs remember and forget too: a fact taken out that
    # is still true must not hide behind "(+1 lines)" there either (#229).
    page, out = transcript()
    page.tool_end(
        "remember",
        "Remembered: Has a cat named Milo\nForgot: Has a cat named `Luna` (2026-12-01)",
        ok=True,
    )
    page.tool_end(
        "remember",
        'Remembered: Has a dog\nAn older fact is still saved: "Has a cat"',
        ok=True,
    )
    page.tool_end("forget", "Forgot: Lives in Boston\nForgot: Works at Acme", ok=True)
    page.tool_end("bash", "one\nForgot: two", ok=True)
    assert "".join(out).splitlines() == [
        "> ⎿ `Remembered: Has a cat named Milo`  ",
        "> ⎿ `Forgot: Has a cat named 'Luna' (2026-12-01)`  ",
        "> ⎿ `Remembered: Has a dog` (+1 lines)  ",
        "> ⎿ `Forgot: Lives in Boston`  ",
        "> ⎿ `Forgot: Works at Acme`  ",
        "> ⎿ `one` (+1 lines)  ",
    ]
    # None of it comes back as the model's own words.
    assert turn_text("assistant", "".join(out)) == ""


def test_the_lines_below_a_step_line_are_taken_out_of_what_the_model_reads() -> None:
    # The model could take them for something it had written itself (#466).
    page, out = transcript()
    page.text("Let me look.")
    page.tool_start("glob", "*.pdf")
    cut = f"{CUT_SHORT}, before every file was looked at. What is not shown here ..."
    page.tool_end("glob", f"No files matched.\n{cut}", ok=True)
    page.tool_start("forget", "Boston, Acme")
    page.tool_end("forget", "Forgot: Lives in Boston\nForgot: Works at Acme", ok=True)
    page.tool_start("read_file", "a.txt")
    page.tool_end("read_file", "Error: none", ok=False)
    own = "> `Forgot: ` begins each line of the list.\n\n> Forgot: the milk"
    page.text(own)
    reply = "".join(out)
    assert f"\n> ⎿ `{CUT_SHORT}, before every file was looked at.`  \n" in reply
    assert turn_text("assistant", reply) == f"Let me look.\n\n{own}"
    # An editor may take the spaces from the ends of lines, or the last line's end.
    tidied = "\n".join(line.rstrip() for line in reply.splitlines())
    assert turn_text("assistant", tidied) == f"Let me look.\n\n{own}"
    page, out = transcript()
    page.tool_end("glob", f"No files matched.\n{cut}", ok=True)
    assert turn_text("assistant", "".join(out).rstrip()) == ""


def test_transcript_parts_the_messages_of_one_reply() -> None:
    out: list[str] = []
    thought: list[str] = []
    page = Transcript(out.append, thought.append)
    page.reasoning("The user wants ")
    page.reasoning("the file.")
    page.text("\n\nI will read the file.")
    page.end_message()  # the agent nudges the model, which then answers
    page.end_message()  # (a step with neither thinking nor text)
    page.reasoning("Now I know.")
    page.text("  ")
    page.text("\nIt has two lines.")
    page.end_message()
    page.finish("It has two lines.")
    assert "".join(out) == "I will read the file.\n\nIt has two lines."
    assert "".join(thought) == "The user wants the file.\n\nNow I know."


def test_an_answer_left_in_the_thinking_shows_in_the_terminal_and_the_chat(
    tmp_path: Path,
) -> None:
    # As Lemonade's llama.cpp streams it: no content, and a plain "stop" (#269).
    stream = sse(
        delta(role="assistant", content=None),
        delta(reasoning_content="The door "),
        delta(reasoning_content="is locked."),
        delta(finish_reason="stop"),
        "[DONE]",
    )
    answer = f"The door is locked.\n\n{THINKING_NOTE}"

    def ask(ui: AgentUI) -> str:
        client = LemonadeClient(
            "http://lemonade.test/v1", transport=httpx.MockTransport(lemonade(stream))
        )
        settings = Settings(home=tmp_path / "home", model="Qwen3.5-9B-GGUF")
        policy = PermissionPolicy("auto")
        return Agent(client, settings, policy, tmp_path, ui=ui).run("Is it locked?")

    thinking = "The door is locked.\n" * (MAX_NUDGES + 1)
    screen = io.StringIO()
    assert ask(cli.TerminalUI(out=screen, color=False)) == answer
    assert screen.getvalue() == (f"{thinking}The door is locked.\n{THINKING_NOTE}\n")

    page, out = transcript()
    page.finish(ask(page))
    assert "".join(out) == answer  # once, though `run` returns it too


def test_an_answer_after_thinking_that_names_a_tool_call_shows_once(
    serve, tmp_path: Path
) -> None:
    # The terminal never showed the answer (#508).
    stream = sse(
        delta(content="No `<tool"),
        delta(content="_call>` for a sum.\n</think>\n\n2 + 2"),
        delta(content=" = 4.", finish_reason="stop"),
        "[DONE]",
    )
    thinking = "No `<tool_call>` for a sum.\n"
    settings = Settings(home=tmp_path / "home", model="Qwen3.5-4B-NPU")
    client = LemonadeClient(
        "http://lemonade.test/v1", transport=httpx.MockTransport(lemonade(stream))
    )
    screen = io.StringIO()
    ui = cli.TerminalUI(out=screen, color=False)
    agent = Agent(client, settings, PermissionPolicy("auto"), tmp_path, ui=ui)
    reply = agent.run("What is 2 + 2?")
    assert reply == "2 + 2 = 4."
    assert screen.getvalue() == f"{thinking}\n2 + 2 = 4.\n"

    editor = serve(lemonade(stream), settings=settings, cwd=tmp_path)
    for model in (settings.model, "hearth-agent"):
        chunks = events(ask(editor, model=model, stream=True))
        assert "".join(deltas(chunks, "reasoning_content")) == thinking
        assert deltas(chunks, "content") == ["2 + 2", " = 4."]


def test_an_answer_cut_off_at_the_limit_says_so_in_the_terminal_and_the_chat(
    tmp_path: Path,
) -> None:
    # It stopped in the middle of a sentence, and nothing said why.
    text = "To turn on dark mode, open Settings and choose"
    stream = sse(
        delta(role="assistant", content=None),
        delta(content=text),
        delta(finish_reason="length"),
        "[DONE]",
    )
    note = CUT_OFF_ANSWER_NOTE.format(limit=2048)

    def ask(ui: AgentUI) -> str:
        client = LemonadeClient(
            "http://lemonade.test/v1", transport=httpx.MockTransport(lemonade(stream))
        )
        settings = Settings(home=tmp_path / "home", model="Qwen3.5-4B-GGUF")
        policy = PermissionPolicy("auto")
        agent = Agent(client, settings, policy, tmp_path, ui=ui)
        return agent.run("How do I turn on dark mode?")

    screen = io.StringIO()
    assert ask(cli.TerminalUI(out=screen, color=False)) == f"{text}\n\n{note}"
    assert screen.getvalue() == f"{text}\n{note}\n"

    page, out = transcript()
    page.finish(ask(page))
    assert "".join(out) == f"{text}\n\n{note}"  # once, though `run` returns it too


def test_transcript_adds_what_did_not_stream() -> None:
    # Thinking that never closed streams as thinking only, so the reply that
    # holds it is sent whole.
    page, out = transcript()
    page.end_message()
    page.finish("  The answer is 4.  ")
    assert "".join(out) == "The answer is 4."

    # What the agent says itself follows what the model said, once: the reply
    # that `run` returns holds the same note.
    page, out = transcript()
    page.text("user user user")
    page.end_message()
    page.notice(LOOP_NOTE)
    page.finish(f"user\n\n{LOOP_NOTE}")
    assert "".join(out) == f"user user user\n\n{LOOP_NOTE}"

    # A note about a reply of which nothing showed stands alone.
    page, out = transcript()
    page.end_message()
    page.notice("(The model gave an empty reply.)")
    page.finish("(The model gave an empty reply.)")
    assert "".join(out) == "(The model gave an empty reply.)"

    # The note that a request was over the server's prompt limit is not part
    # of the reply either. It stood there alone, with no answer (#380).
    page, out = transcript()
    page.end_message()
    note = over_limit_notice("m", 5000, 4096)
    page.notice(note)
    page.finish("The answer is 4.")
    assert "".join(out) == f"{note}\n\nThe answer is 4."

    # A note from before the model's last message is not in the reply `run`
    # returns, such as the one before an image is read on its own (#306).
    page, out = transcript()
    page.notice("(Reading image 1 on its own first.)")
    page.reasoning("A note that says: buy milk.")
    page.end_message()
    page.end_message()  # the answer, all of it left in the thinking
    page.finish("It says to buy milk.")
    assert "".join(out) == "(Reading image 1 on its own first.)\n\nIt says to buy milk."

    # An empty reply adds nothing.
    page, out = transcript()
    page.end_message()
    page.finish("")
    assert out == []


def test_transcript_looks_for_its_reader_before_each_tool() -> None:
    def gone() -> None:
        raise RuntimeError("nobody is reading")

    out: list[str] = []
    page = Transcript(out.append, out.append, gone)
    page.text("One moment.")
    with pytest.raises(RuntimeError, match="nobody is reading"):
        page.tool_start("bash", "rm -r build")
    assert out == ["One moment."]


# -- who may ask --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("origin", "refused"),
    [
        (None, False),  # an editor or a script names none
        ("vscode-webview://1a2b3c", False),
        ("VSCODE-FILE://vscode-app", False),
        ("https://example.com", True),
        ("http://localhost:3000", True),  # a page a local server shows
        ("http://127.0.0.1", True),
        ("chrome-extension://abcdefgh", True),
        ("null", True),  # a page that hides where it came from
        ("file://", True),
        ("localhost:3000", True),
        ("", True),
    ],
)
def test_requests_from_a_browser_are_told_apart(
    origin: str | None, refused: bool
) -> None:
    assert from_browser(origin) is refused


def test_names_for_this_computer() -> None:
    for name in ("localhost", "LOCALHOST.", "app.localhost", "127.0.0.1", "127.8.9.1"):
        assert is_local_name(name)
    for name in ("[::1]", "::1", "::ffff:127.0.0.1"):
        assert is_local_name(name)
    for name in ("", "example.com", "localhost.example.com", "192.168.1.20", "0.0.0.0"):
        assert not is_local_name(name)


def test_a_browser_gets_no_answer(serve, tmp_path: Path) -> None:
    seen: list[dict] = []
    client = serve(
        lemonade(step("hi"), seen),
        settings=agent_settings(tmp_path, permission_mode="auto"),
        cwd=tmp_path,
    )
    for model in ("hearth-agent", AGENT):
        assert ask_agent(client, model=model).status_code == 200
    seen.clear()
    # The request a page can send without the browser asking the server first.
    for origin in ("https://example.com", "http://localhost:3000", "null"):
        page = {"Origin": origin, "Content-Type": "text/plain"}
        for model in ("hearth-agent", AGENT):
            body = json.dumps({"model": model, "messages": [{"role": "user"}]})
            response = client.post("/chat/completions", content=body, headers=page)
            assert response.status_code == 403
            assert response.headers["connection"] == "close"
            assert response.json()["error"] == {
                "message": "This server does not answer requests from a browser.",
                "type": "forbidden",
            }
        assert client.get("/models", headers=page).status_code == 403
    assert seen == []  # nothing reached Lemonade
    # VS Code's own windows are not a browser.
    editor = {"Origin": "vscode-file://vscode-app"}
    assert ask_agent(client, headers=editor).status_code == 200


def test_a_refusal_is_read_even_when_the_request_was_large(serve) -> None:
    # The request is refused before its body is read. Were the connection
    # closed with the body unread, it would be reset, and the reset can
    # overtake the answer.
    client = serve(lemonade())
    body = json.dumps(
        {"model": AGENT, "messages": [{"role": "user"}], "x": "y" * 4_000_000}
    )
    for _ in range(5):
        response = client.post(
            "/chat/completions",
            content=body,
            headers={"Origin": "https://example.com"},
        )
        assert response.status_code == 403
        assert "browser" in response.json()["error"]["message"]


def test_a_name_that_only_points_here_gets_no_answer(serve, tmp_path: Path) -> None:
    # A page can give this computer a name of its own (DNS rebinding), and its
    # requests to that name then need name no origin.
    seen: list[dict] = []
    client = serve(lemonade(step("hi"), seen), settings=agent_settings(tmp_path))
    theirs = {"Host": "evil.example:13315"}
    for response in (
        ask_agent(client, headers=theirs),
        ask(client, model=AGENT, headers=theirs),
        client.get("/models", headers=theirs),
    ):
        assert response.status_code == 403
        assert "must be sent to localhost, not to 'evil.example'" in response.text
    assert seen == []
    for name in ("localhost:13315", "127.0.0.1", "[::1]:13315"):
        assert client.get("/models", headers={"Host": name}).status_code == 200


def test_the_agent_only_answers_this_computer(serve, tmp_path: Path) -> None:
    # Listening on the network offers the model to it, but not the agent.
    seen: list[dict] = []
    client = serve(
        lemonade(step("hi"), seen),
        settings=agent_settings(tmp_path, permission_mode="auto"),
        client_address="192.168.1.20",
    )
    response = ask_agent(client, headers={"Host": "my-pc.lan:13315"})
    assert response.status_code == 403
    assert "only answers requests made on this computer" in response.text
    assert seen == []
    plain = ask(client, model=AGENT, headers={"Host": "my-pc.lan:13315"})
    assert plain.json()["choices"][0]["message"]["content"] == "hi"


def test_a_dropped_connection_prints_no_traceback(
    serve, capsys: pytest.CaptureFixture[str]
) -> None:
    server = ProxyServer(
        ("127.0.0.1", 0),
        LemonadeClient("http://lemonade.test/v1"),
        Settings(),
    )
    with server:
        for error in (ConnectionResetError("reset by peer"), ValueError("a bug")):
            try:
                raise error
            except (ConnectionError, ValueError):
                server.handle_error(None, ("127.0.0.1", 50000))
    printed = capsys.readouterr().err
    assert "a bug" in printed and "reset by peer" not in printed


# -- the command --------------------------------------------------------------------


def test_serve_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    settings = Settings(base_url="http://lemonade.test/v1", home=tmp_path / "home")
    transport = httpx.MockTransport(lemonade())
    served: list[ProxyServer] = []

    def until_ctrl_c(server: ProxyServer) -> None:
        served.append(server)
        raise KeyboardInterrupt

    monkeypatch.setattr(ProxyServer, "serve_forever", until_ctrl_c)
    assert cli.serve(settings, ui, "127.0.0.1", 0, transport, cwd=tmp_path) == 0
    assert isinstance(ui.out, io.StringIO)
    shown = ui.out.getvalue()
    assert f"Chat Completions URL: {served[0].url}/chat/completions" in shown
    assert "serving Lemonade at http://lemonade.test/v1" in shown
    # The agent gets the folder, the model's real context window, and no
    # permission to change anything unless the mode is auto.
    assert (served[0].cwd, served[0].context_tokens) == (tmp_path.resolve(), 16384)
    assert (
        f"hearth-agent works in {tmp_path.resolve()} · permissions: readonly" in shown
    )
    assert "--mode auto lets it change files" in shown
    assert "is not saved as UTF-8" not in shown

    # What the agent remembers is in an encoding Hearth does not read (#417).
    settings.home.mkdir()
    settings.memory_path.write_bytes("- Uses WSL\r\n".encode("utf-16-le"))
    settings.permission_mode = "auto"
    assert cli.serve(settings, ui, "127.0.0.1", 0, transport) == 0
    assert served[1].cwd == Path.cwd().resolve()
    shown = ui.out.getvalue()
    assert shown.rstrip().endswith("permissions: auto\nCtrl-C to stop")
    assert shown.count(f"{settings.memory_path} is not saved as UTF-8") == 1

    # A port that is taken, and a Lemonade that is down.
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        assert cli.serve(settings, ui, "127.0.0.1", port, transport) == 1
    assert f"Cannot listen on 127.0.0.1:{port}" in ui.out.getvalue()

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    assert cli.serve(settings, ui, transport=httpx.MockTransport(down)) == 1
    assert "Could not reach Lemonade" in ui.out.getvalue()

    # A folder for the agent that is not there.
    assert cli.serve(settings, ui, transport=transport, cwd=tmp_path / "gone") == 1
    assert f"{tmp_path / 'gone'} is not a folder." in ui.out.getvalue()


def test_main_runs_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, int, Path | None]] = []
    monkeypatch.setattr(
        cli,
        "serve",
        lambda settings, ui, host, port, cwd: (
            calls.append((settings.model, host, port, cwd)) or 0
        ),
    )
    assert cli.main(["serve"]) == 0
    assert (
        cli.main(
            ["serve", "--port", "8080", "--host", "0.0.0.0", "-m", "x", "--cwd", "/p"]
        )
        == 0
    )
    assert calls[0][1:] == ("127.0.0.1", 13315, None)
    assert calls[1] == ("x", "0.0.0.0", 8080, Path("/p"))


# -- loading the model at the start (#396) ------------------------------------------


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[ProxyServer]:
    """The servers that `hearth serve` ran: each sends the model one message,
    and Ctrl-C ends it."""
    ran: list[ProxyServer] = []

    def one_message(server: ProxyServer) -> None:
        ran.append(server)
        hi = [{"role": "user", "content": "hi"}]
        server.client.chat(hi, model=server.settings.model)
        raise KeyboardInterrupt

    monkeypatch.setattr(ProxyServer, "serve_forever", one_message)
    return ran


def lemonade_settings(tmp_path: Path) -> Settings:
    return Settings(
        base_url="http://lemonade.test/v1", backend="lemonade", home=tmp_path / "home"
    )


def shown_by(ui: cli.TerminalUI) -> str:
    assert isinstance(ui.out, io.StringIO)
    return ui.out.getvalue()


@pytest.mark.real_schema_tokens
@pytest.mark.parametrize("backend", ["lemonade", "ollama"])
@pytest.mark.parametrize(
    "runs",
    [("-p hi", "serve"), ("serve", "-p hi"), ("-p hi", "-p hi")],
    ids=["chat then serve", "serve then chat", "chat twice"],
)
def test_serve_and_the_chat_ask_for_one_window_with_the_mcp_tools(
    backend: str,
    runs: tuple[str, str],
    served: list[ProxyServer],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # The model is still loaded from the first run, so the second must ask for
    # the window it has: on Ollama each request names one, and another window
    # means another load.
    asked: list[tuple[str, int | None]] = []
    real = fake_ollama() if backend == "ollama" else fake_lemonade()

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith(("/load", "/api/generate")):
            body = json.loads(request.content)
            size = body.get("ctx_size") or body["options"]["num_ctx"]
            asked.append(("load", size))
        elif path.endswith(("/chat/completions", "/api/chat")):
            size = json.loads(request.content).get("options", {}).get("num_ctx")
            asked.append(("chat", size))
        return real.handle_request(request)

    tools = [mcp_tool(tool=f"Tool{n}") for n in range(15)]
    home = tmp_path / "home"
    home.mkdir()
    (home / "mcp.json").write_text('{"mcpServers": {"home": {"command": "x"}}}')
    monkeypatch.setattr(
        cli, "start_servers", lambda *args, **kwargs: (FakeBridge(tools), [])
    )
    monkeypatch.setenv("HEARTH_HOME", str(home))
    monkeypatch.setenv("HEARTH_BACKEND", backend)
    monkeypatch.setenv("HEARTH_BASE_URL", "http://model.test/v1")
    monkeypatch.delenv("HEARTH_MODEL", raising=False)
    connect, transport = cli.connect, httpx.MockTransport(handler)
    monkeypatch.setattr(
        cli, "connect", lambda settings, _=None: connect(settings, transport)
    )

    for run in runs:
        port = ["--port", "0"] if run == "serve" else []
        code = cli.main([*run.split(" ", 1), *port, "--cwd", str(tmp_path)])
        assert code == 0

    settings = cli.build_settings(cli.parse_args([]))
    cli.connect(settings).close()  # it sets the server's default budget
    size = asked[0][1]
    assert size is not None
    # Each count of the schemas is rounded, so the sum is a token or two off.
    assert abs(size - context_window(settings) - schema_tokens(tools)) <= 2
    chat = ("chat", size if backend == "ollama" else None)
    assert asked == [("load", size), chat, chat]
    assert [server.context_tokens for server in served] == [size] * runs.count("serve")


@pytest.mark.parametrize(
    ("before", "loads_it"),
    [(0, True), (9007, True), (31535, False)],
    ids=["not loaded", "too small", "room enough"],
)
def test_serve_loads_the_model_by_the_rules_of_the_chat(
    before: int, loads_it: bool, served: list[ProxyServer], tmp_path: Path
) -> None:
    settings = lemonade_settings(tmp_path)
    needed = context_window(settings)
    loaded = {settings.model: before} if before else {}
    loads: list[dict[str, Any]] = []
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    transport = fake_lemonade(loaded=loaded, loads=loads)
    assert cli.serve(settings, ui, "127.0.0.1", 0, transport, cwd=tmp_path) == 0
    wanted = {"model_name": settings.model, "ctx_size": needed}
    assert loads == ([wanted] if loads_it else [])
    assert served[0].context_tokens == (needed if loads_it else before)
    text = shown_by(ui)
    line = f"Loading {settings.model} with a context window of {needed:,} tokens…\n"
    assert (line in text) is loads_it
    if loads_it:  # the URL is shown once the model is ready
        assert text.index(line) < text.index("Chat Completions URL")


@pytest.mark.parametrize(
    ("chosen", "window"),
    [(65536, 65536), (4096, None), (-1, None)],
    ids=["bigger", "smaller", "automatic"],
)
def test_serve_keeps_a_bigger_window_that_the_user_set_in_lemonade(
    chosen: int, window: int | None, served: list[ProxyServer], tmp_path: Path
) -> None:
    # An editor's requests go on as they are, and one that fitted Lemonade's
    # window did not fit Hearth's own (#396). The chat cuts its own to fit.
    settings = lemonade_settings(tmp_path)
    loads: list[dict[str, Any]] = []
    real = fake_lemonade(loads=loads)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/options"):
            return httpx.Response(200, json={"effective": {"ctx_size": chosen}})
        return real.handle_request(request)

    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    transport = httpx.MockTransport(handler)
    code = cli.serve(settings, ui, "127.0.0.1", 0, transport, cwd=tmp_path)
    assert code == 0
    wanted = window or context_window(settings)
    assert [load["ctx_size"] for load in loads] == [wanted]
    assert served[0].context_tokens == wanted
    client = LemonadeClient("http://lemonade.test/v1", transport=transport)
    client.load(settings.model, 9007)
    cli.load_or_warn(client, settings, ui)
    assert loads[-1]["ctx_size"] == context_window(settings)


def test_a_failed_load_names_the_window_it_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ProxyServer, "serve_forever", lambda self: None)
    real = fake_lemonade(load_error="not enough memory")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/options"):
            return httpx.Response(200, json={"effective": {"ctx_size": 65536}})
        return real.handle_request(request)

    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    transport = httpx.MockTransport(handler)
    settings = lemonade_settings(tmp_path)
    cli.serve(settings, ui, "127.0.0.1", 0, transport, cwd=tmp_path)
    text = " ".join(shown_by(ui).split())
    assert "with a context window of 65,536 tokens: Lemonade returned" in text


def test_serve_goes_on_without_a_model_it_cannot_ask_for(
    served: list[ProxyServer], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # HEARTH_MODEL set by a script with Windows' line endings. The editor sends
    # a name of its own, but Hearth ended before it served anything.
    windows: list[int] = []
    monkeypatch.setattr(
        ProxyServer, "serve_forever", lambda self: windows.append(self.context_tokens)
    )
    settings = lemonade_settings(tmp_path)
    settings.model = "Qwen3.5-4B-NPU\r"
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    code = cli.serve(settings, ui, "127.0.0.1", 0, fake_lemonade(), cwd=tmp_path)
    assert code == 0 and windows == [32768]
    assert "Could not load 'Qwen3.5-4B-NPU\\r': Invalid non-printable" in shown_by(ui)


def test_what_is_not_there_is_said_and_the_rest_is_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    windows: list[int] = []
    monkeypatch.setattr(
        ProxyServer, "serve_forever", lambda self: windows.append(self.context_tokens)
    )
    settings = lemonade_settings(tmp_path)
    settings.model = "Qwen3-9B-NPU"
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    transport = fake_lemonade(load_error="model not found")
    code = cli.serve(settings, ui, "127.0.0.1", 0, transport, cwd=tmp_path)
    assert code == 0 and windows == [32768]
    text = shown_by(ui)
    assert "Could not load Qwen3-9B-NPU: " in text and "will choose" not in text


def test_a_failed_load_on_ollama_says_what_happens_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each request names its window there: Ollama does not choose one.
    monkeypatch.setattr(ProxyServer, "serve_forever", lambda self: None)
    real = fake_ollama()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            return httpx.Response(500, json={"error": "requires more system memory"})
        return real.handle_request(request)

    settings = Settings(
        base_url="http://ollama.test:11434",
        backend="ollama",
        model="gpt-oss:20b",
        home=tmp_path / "home",
    )
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    transport = httpx.MockTransport(handler)
    code = cli.serve(settings, ui, "127.0.0.1", 0, transport, cwd=tmp_path)
    text = " ".join(shown_by(ui).split())
    assert code == 0 and "requires more system memory" in text
    assert "Each message asks for it again with that window. `hearth --doctor`" in text
    assert "will choose" not in text


def test_what_the_load_raises_comes_out_of_the_wait() -> None:
    # Lost on the load's own thread, it left `hearth serve` waiting for ever.
    def fails() -> None:
        raise ValueError("odd")

    with pytest.raises(ValueError, match="odd"):
        cli.until_ctrl_c(fails)
    given = cli.until_ctrl_c(lambda: threading.current_thread().daemon)
    assert given, "Python waits for any other thread when Hearth ends"


@pytest.mark.parametrize("fails", ["the load", "every request"])
def test_serve_goes_on_when_the_load_fails(
    fails: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = lemonade_settings(tmp_path)
    real = fake_lemonade(load_error="not enough memory")
    answered: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        # Gone once connect() has found it.
        if fails == "every request" and answered:
            raise httpx.ConnectError("refused")
        answered.append(request.url.path)
        return real.handle_request(request)

    windows: list[int] = []
    monkeypatch.setattr(
        ProxyServer, "serve_forever", lambda self: windows.append(self.context_tokens)
    )
    ui, chat = (cli.TerminalUI(out=io.StringIO(), color=False) for _ in range(2))
    transport = httpx.MockTransport(handler)
    assert cli.serve(settings, ui, "127.0.0.1", 0, transport, cwd=tmp_path) == 0
    assert windows == [32768]
    # The chat's own warning, whole.
    client = LemonadeClient("http://lemonade.test/v1", transport=transport)
    cli.load_or_warn(client, settings, chat)
    warning = shown_by(chat)
    said = " ".join(warning.split())
    assert "Could not load Qwen3.5-4B-NPU with a context window of" in said
    assert "Lemonade will choose the window when the model loads." in said
    assert shown_by(ui).startswith(warning)


def test_a_taken_port_is_found_before_the_model_loads(tmp_path: Path) -> None:
    loads: list[dict[str, Any]] = []
    settings = lemonade_settings(tmp_path)
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    transport = fake_lemonade(loads=loads)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        code = cli.serve(settings, ui, "127.0.0.1", port, transport, cwd=tmp_path)
    assert code == 1 and loads == []
    assert shown_by(ui).startswith(f"Cannot listen on 127.0.0.1:{port}")


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch) -> list[ProxyServer]:
    """The servers that `hearth serve` makes, from before the model loads."""
    made: list[ProxyServer] = []

    class Noted(ProxyServer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(cli, "ProxyServer", Noted)
    return made


def test_a_request_during_the_load_is_answered_after_it(
    made: list[ProxyServer], tmp_path: Path
) -> None:
    order: list[str] = []
    loading, go_on = threading.Event(), threading.Event()
    real = fake_lemonade()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/load"):
            loading.set()
            go_on.wait(10)
            order.append("loaded")
        elif request.url.path.endswith("/chat/completions"):
            order.append("asked")
        return real.handle_request(request)

    settings = lemonade_settings(tmp_path)
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    transport = httpx.MockTransport(handler)
    command = threading.Thread(
        target=cli.serve,
        args=(settings, ui, "127.0.0.1", 0, transport, tmp_path),
        daemon=True,
    )
    command.start()
    try:
        assert loading.wait(10)
        with (
            httpx.Client(base_url=made[0].url, trust_env=False, timeout=10) as client,
            concurrent.futures.ThreadPoolExecutor() as pool,
            contextlib.ExitStack() as held,
        ):
            # There is room for more than the 5 that wait by default.
            for _ in range(8):
                address = made[0].server_address[:2]
                held.enter_context(socket.create_connection(address, timeout=1))
            reply = pool.submit(ask, client)
            with pytest.raises(TimeoutError):  # neither refused nor answered
                reply.result(0.3)
            go_on.set()
            message = reply.result(10).json()["choices"][0]["message"]
        assert message["content"] == "Hello from the NPU"
        assert order == ["loaded", "asked"]
    finally:
        go_on.set()
        if made:
            made[0].shutdown()
        command.join(10)


def test_ctrl_c_ends_serve_while_the_model_loads(
    served: list[ProxyServer], made: list[ProxyServer], tmp_path: Path
) -> None:
    # Pressed during the wait for Lemonade's answer, which on Windows nothing
    # wakes: waited for directly, Hearth would end once the model had loaded.
    real = fake_lemonade()
    answer = threading.Event()
    ended: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/load"):
            # From another thread, so that it comes in the middle of the wait.
            threading.Timer(0.1, _thread.interrupt_main).start()
            try:
                answer.wait(10)
            finally:
                ended.append("the load")
        return real.handle_request(request)

    settings = lemonade_settings(tmp_path)
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    transport = httpx.MockTransport(handler)
    code = uninterrupted(
        lambda: cli.serve(settings, ui, "127.0.0.1", 0, transport, cwd=tmp_path)
    )
    still_loading = not ended
    answer.set()
    assert code == 0 and still_loading and served == []
    assert shown_by(ui).endswith("tokens…\nStopped.\n")
    assert made[0].socket.fileno() == -1  # it no longer listens


@pytest.mark.parametrize("port", ["99999", "-1", "http"])
def test_serve_refuses_a_port_that_is_none(
    port: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # Listening on 99999 ended in OverflowError (#400).
    with pytest.raises(SystemExit) as stopped:
        cli.main(["serve", "--port", port])
    assert stopped.value.code == 2
    assert f"'{port}' is not a port" in capsys.readouterr().err
