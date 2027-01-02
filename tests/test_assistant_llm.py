"""Tests for the Lemonade client, using streams shaped like real NPU output."""

import json
from typing import Any

import httpx
import pytest

from hearth.config import encode_text
from hearth.llm import (
    ATTRIBUTE_ESCAPED,
    ATTRIBUTE_LEFT_OVER,
    ATTRIBUTE_TWICE,
    ATTRIBUTES,
    ATTRIBUTES_MIXED,
    ATTRIBUTES_UNENDED,
    ATTRIBUTES_UNREAD,
    CUT_OFF,
    LOOPED_CALL,
    PYTHON,
    REPETITION,
    UNCLEAR_END,
    UNCLEAR_XML,
    ChatClient,
    Completion,
    LemonadeClient,
    OllamaClient,
    ServerError,
    ThinkingFilter,
    Timing,
    ToolCallTextFilter,
    _in_tool_call,
    alias_note,
    drop_repeated_token,
    flatten_tool_history,
    loop_start,
    parse_arguments,
    parse_harmony,
    parse_text_tool_calls,
    rename_aliases,
    split_thinking,
    strip_leaked_turns,
    strip_tool_call_text,
    thinks_first,
)
from hearth.tools import ReadFileTool


def sse(*chunks: dict | str) -> bytes:
    lines = []
    for chunk in chunks:
        payload = chunk if isinstance(chunk, str) else json.dumps(chunk)
        lines.append(f"data: {payload}\n\n")
    return "".join(lines).encode()


def delta(finish_reason=None, **fields) -> dict:
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish_reason}]}


# Recorded from Lemonade 2026.49 with Qwen3-4B-Instruct-2507-NPU: the raw tag
# text streams as content, "finish_reason: stop" comes before the structured
# tool_calls delta, and the call id is "-".
NPU_TOOL_STREAM = sse(
    delta(content="<tool_call>"),
    delta(content='\n{"name":'),
    delta(content=' "bash",'),
    delta(content=' "arguments": {"command'),
    delta(content='": "ls /'),
    delta(content='tmp"}}\n</tool_call>'),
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


def make_client(handler) -> LemonadeClient:
    return LemonadeClient(
        "http://lemonade.test/v1", transport=httpx.MockTransport(handler)
    )


def stream_response(body: bytes):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )

    return handler


def test_npu_tool_call_stream_is_parsed_and_tags_hidden() -> None:
    shown: list[str] = []
    client = make_client(stream_response(NPU_TOOL_STREAM))

    result = client.chat(
        [{"role": "user", "content": "hi"}], model="m", on_text=shown.append
    )

    assert shown == []  # nothing but the hidden tool call
    assert result.content == ""
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call.name == "bash"
    assert call.arguments == {"command": "ls /tmp"}
    assert call.id.startswith("call_")
    assert result.finish_reason == "stop"
    assert result.usage["prompt_tokens"] == 154


def test_text_reply_streams_and_reasoning_is_separate() -> None:
    body = sse(
        delta(reasoning_content="thinking..."),
        delta(content="Hello! How"),
        delta(content=" are you?", finish_reason="stop"),
        "[DONE]",
    )
    shown: list[str] = []
    thoughts: list[str] = []
    client = make_client(stream_response(body))

    result = client.chat(
        [], model="m", on_text=shown.append, on_reasoning=thoughts.append
    )

    assert "".join(shown) == "Hello! How are you?"
    assert result.content == "Hello! How are you?"
    assert result.reasoning == "thinking..."
    assert result.tool_calls == []


class FakeClock:
    """Gives the next time on each call, and notes how many chunks had come."""

    def __init__(self, *times: float) -> None:
        self.times = list(times)
        self.chunks = 0
        self.chunks_seen: list[int] = []

    def chunk(self) -> None:
        self.chunks += 1

    def __call__(self) -> float:
        self.chunks_seen.append(self.chunks)
        return self.times.pop(0)


def test_chat_times_the_wait_for_the_first_token_and_the_decoding() -> None:
    body = sse(
        delta(role="assistant"),  # no token yet
        delta(reasoning_content="Let me think."),  # thinking is a token
        delta(content="Hello"),
        delta(content=" there", finish_reason="stop"),
        {"choices": [], "usage": {"prompt_tokens": 2000, "completion_tokens": 5}},
        "[DONE]",
    )
    clock = FakeClock(100.0, 104.5, 116.5)
    client = LemonadeClient(
        "http://lemonade.test/v1",
        transport=httpx.MockTransport(stream_response(body)),
        clock=clock,
    )

    result = client.chat([], model="m", on_event=clock.chunk)

    assert result.timing == Timing(first_token=4.5, decoding=12.0)
    # Before the request, at the second chunk, and at the end of the stream.
    assert clock.chunks_seen == [0, 2, 6]


def test_a_reply_without_tokens_is_not_timed() -> None:
    body = sse({"choices": [], "usage": {"prompt_tokens": 10}}, "[DONE]")
    clock = FakeClock(100.0)
    client = LemonadeClient(
        "http://lemonade.test/v1",
        transport=httpx.MockTransport(stream_response(body)),
        clock=clock,
    )
    assert client.chat([], model="m").timing is None
    assert clock.chunks_seen == [0]


def test_text_only_tool_call_falls_back_to_parsing() -> None:
    body = sse(
        delta(content="Let me look.\n<tool_call>"),
        delta(content='{"name": "read_file", "arguments": {"path": "a.txt"}}'),
        delta(content="</tool_call>"),
        "[DONE]",
    )
    shown: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="m", on_text=shown.append
    )

    assert "".join(shown) == "Let me look.\n"
    assert result.content == "Let me look."
    assert [(c.name, c.arguments) for c in result.tool_calls] == [
        ("read_file", {"path": "a.txt"})
    ]


def test_streamed_argument_fragments_are_joined_and_ids_made_unique() -> None:
    body = sse(
        delta(
            tool_calls=[
                {"index": 0, "id": "x", "function": {"name": "glob", "arguments": ""}}
            ]
        ),
        delta(tool_calls=[{"index": 0, "function": {"arguments": '{"pattern":'}}]),
        delta(tool_calls=[{"index": 0, "function": {"arguments": ' "*.py"}'}}]),
        delta(
            tool_calls=[
                {"index": 1, "id": "x", "function": {"name": "grep", "arguments": "{"}}
            ]
        ),
        "[DONE]",
    )
    result = make_client(stream_response(body)).chat([], model="m")

    first, second = result.tool_calls
    assert first.id == "x"
    assert first.arguments == {"pattern": "*.py"}
    assert second.id != "x"
    assert second.parse_error is not None


def test_request_body_includes_tools_and_stream() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, content=sse(delta(content="ok"), "[DONE]"))

    tools = [{"type": "function", "function": {"name": "t"}}]
    make_client(handler).chat(
        [{"role": "user", "content": "x"}], model="M", tools=tools, max_tokens=7
    )

    assert seen["model"] == "M"
    assert seen["stream"] is True
    assert seen["tools"] == tools
    assert seen["max_tokens"] == 7


def test_http_error_message_is_surfaced() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404, json={"error": {"message": "Model 'nope' was not found."}}
        )

    with pytest.raises(ServerError, match="HTTP 404: Model 'nope' was not found"):
        make_client(handler).chat([], model="nope")


def test_error_event_mid_stream_raises() -> None:
    body = sse(delta(content="par"), {"error": {"message": "backend crashed"}})
    with pytest.raises(ServerError, match="backend crashed"):
        make_client(stream_response(body)).chat([], model="m")


def test_connection_failure_raises_lemonade_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    client = make_client(handler)
    with pytest.raises(ServerError, match="Cannot reach Lemonade"):
        client.health()
    with pytest.raises(ServerError, match="Lost connection"):
        client.chat([], model="m")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<html>some other web app</html>"),
        httpx.Response(200, json=["not", "an", "object"]),
    ],
)
def test_non_lemonade_answer_raises_lemonade_error(response: httpx.Response) -> None:
    client = make_client(lambda request: response)
    with pytest.raises(ServerError):
        client.health()


def test_server_info_endpoints() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/health":
            return httpx.Response(200, json={"status": "ok", "version": "1"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "a"}, "junk"]})
        if request.url.path == "/v1/models/a":
            return httpx.Response(200, json={"id": "a", "context_length": 4096})
        return httpx.Response(500, text="boom")

    with make_client(handler) as client:
        assert client.health()["version"] == "1"
        assert client.list_models() == [{"id": "a"}]
        assert client.model_info("a")["context_length"] == 4096
        with pytest.raises(ServerError, match="HTTP 500: boom"):
            client.model_info("b")


@pytest.mark.parametrize(
    ("raw", "expected", "has_error"),
    [
        (None, {}, False),
        ("", {}, False),
        ({"a": 1}, {"a": 1}, False),
        ('{"a": 1}', {"a": 1}, False),
        ('```json\n{"a": 1}\n```', {"a": 1}, False),
        ("[1, 2]", {}, True),
        ("{not json", {}, True),
        ([{"content": "x"}], {}, True),
        (3, {}, True),
    ],
)
def test_parse_arguments(raw, expected, has_error) -> None:
    arguments, error, note = parse_arguments(raw)
    assert arguments == expected
    assert (error is not None) == has_error
    assert note == ""


@pytest.mark.parametrize(
    ("raw", "expected", "note"),
    [
        # The two slips gpt-oss made in the benchmark (#115).
        (
            '{"path":"newsdesk/feeds/parse.py","offset":380,"limit":50"}',
            {"path": "newsdesk/feeds/parse.py", "offset": 380, "limit": 50},
            'the " after 50',
        ),
        ('{"path":"notes.txt",}', {"path": "notes.txt"}, "the comma before }"),
        ('{"a": [1, 2,\n], "b": true"}', {"a": [1, 2], "b": True}, None),
        ('{"a": -1.5e3", "b": null"}', {"a": -1500.0, "b": None}, None),
    ],
)
def test_parse_arguments_puts_right_a_slip(raw, expected, note) -> None:
    arguments, error, told = parse_arguments(raw)
    assert arguments == expected and error is None
    assert told.startswith("(The arguments were not valid JSON; read them without ")
    if note:
        assert note in told


@pytest.mark.parametrize(
    "raw",
    [
        # Inside a string, nothing is a slip: the comma and quote are content.
        '{"content": "a,}", "x": 1,}x',
        '{"content": "limit: 50"}"}',
        # A quote after a number that is not before , } or ].
        '{"a": 5"b": 1}',
        # A quote after a string, or with a space after the number.
        '{"a": "5"", "b": 1}',
        '{"a": 5 ", "b": 1}',
        # Cut off: dropping characters cannot finish it.
        '{"path": "a.txt", "content": "half,',
        '{"path": "a.txt",',
    ],
)
def test_parse_arguments_leaves_unclear_json_an_error(raw) -> None:
    arguments, error, note = parse_arguments(raw)
    assert arguments == {} and error and note == ""
    assert error.startswith("arguments are not valid JSON")


def test_a_repair_leaves_strings_as_they_were() -> None:
    raw = '{"content": "x,]\\"y\\"50\\",}", "n": 2,}'
    arguments, error, note = parse_arguments(raw)
    assert error is None and note
    assert arguments == {"content": 'x,]"y"50",}', "n": 2}


def test_a_text_call_with_a_slip_runs_with_a_note() -> None:
    text = (
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.txt",}}</tool_call>'
    )
    (call,) = parse_text_tool_calls(text)
    assert call.name == "read_file" and call.arguments == {"path": "a.txt"}
    assert call.parse_error is None and "the comma before }" in call.note
    assert json.loads(call.raw_arguments) == {"path": "a.txt"}


def test_a_text_call_cut_off_at_the_limit_is_not_repaired() -> None:
    # The reply stopped before </tool_call>: the call may not be whole, so
    # its slip is not put right and it is not run.
    text = '<tool_call>{"name": "read_file", "arguments": {"path": "a.txt",}}'
    (call,) = parse_text_tool_calls(text, cut_short=True)
    assert call.cut_off and call.arguments == {} and call.note == ""


def test_a_text_call_with_list_arguments_is_told_to_the_model() -> None:
    # Raised AttributeError out of the client before #85.
    text = (
        '<tool_call>{"name": "todo_write", '
        '"arguments": [{"content": "x", "status": "pending"}]}</tool_call>'
    )
    (call,) = parse_text_tool_calls(text)
    assert call.name == "todo_write" and call.arguments == {}
    assert call.parse_error == "arguments must be a JSON object"


def test_parse_text_tool_calls_skips_garbage() -> None:
    text = (
        "<tool_call>not json</tool_call>"
        '<tool_call>{"no_name": 1}</tool_call>'
        "<tool_call></tool_call>"
        '<tool_call>{"name": "x", "parameters": {"k": "v"}}</tool_call>'
    )
    calls = parse_text_tool_calls(text)
    assert [(c.name, c.arguments) for c in calls] == [("x", {"k": "v"})]


def test_parse_text_tool_calls_accepts_other_name_keys() -> None:
    # Recorded from Qwen3-4B-Instruct-2507-NPU, which wrote "function".
    text = (
        '<tool_call>\n{"function": "todo_write", "arguments": {"todos": []}}\n'
        "</tool_call></tool_call>"
        '<tool_call>{"tool": "glob", "arguments": {"pattern": "*"}}</tool_call>'
        '<tool_call>{"type": "function", "function": {"name": "bash", '
        '"arguments": "{\\"command\\": \\"ls\\"}"}}</tool_call>'
    )
    calls = parse_text_tool_calls(text)
    assert [(c.name, c.arguments) for c in calls] == [
        ("todo_write", {"todos": []}),
        ("glob", {"pattern": "*"}),
        ("bash", {"command": "ls"}),
    ]


def test_broken_json_call_with_a_name_is_reported_not_dropped() -> None:
    text = '<tool_call>{"name": "write_file", "arguments": {"path" "x"}}</tool_call>'
    (call,) = parse_text_tool_calls(text)
    assert call.name == "write_file" and call.arguments == {}
    assert call.parse_error and "not valid JSON" in call.parse_error
    assert call.raw_arguments.startswith('{"name": "write_file"')


def test_strip_tool_call_text() -> None:
    text = 'Before <tool_call>{"name": "x"}</tool_call></tool_call> after'
    assert strip_tool_call_text(text) == "Before  after"


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 11, 1000])
def test_text_filter_handles_any_chunking(size: int) -> None:
    text = (
        'Plain <b>html</b> stays. <tool_call>{"name": "x"}</tool_call>'
        "</tool_call>Then more text <tool"
    )
    text_filter = ToolCallTextFilter()
    out = "".join(
        text_filter.feed(text[i : i + size]) for i in range(0, len(text), size)
    )
    out += text_filter.flush()
    assert out == "Plain <b>html</b> stays. Then more text <tool"


def test_text_filter_drops_unclosed_call_on_flush() -> None:
    text_filter = ToolCallTextFilter()
    assert text_filter.feed("hi <tool_call>{") == "hi "
    assert text_filter.flush() == ""


@pytest.mark.parametrize(
    ("before", "final_chunk", "expected"),
    [
        # Recorded endings from the NPU backend, against streaming-off output.
        ('print("hi', '")")', '")'),
        ("1, 2, 3,", " 4, 5..", " 4, 5."),
        ('pip."}}\n</tool_call>', "</tool_call>", ""),
        ("Hello there", "! 😊", "! 😊"),  # nothing repeated, nothing removed
        ("Wow", "!!!!", "!!"),
        # Qwen gives each digit its own token: recorded "100" arrived as "1000".
        ("", "1000", "100"),
        ("The total is ", "10000", "1000"),  # one repeated 0, not "00"
        ("", "", ""),
    ],
)
def test_drop_repeated_token(before: str, final_chunk: str, expected: str) -> None:
    assert drop_repeated_token(before, final_chunk) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Both from Qwen3.5-4B-NPU benchmark runs.
        ("Now I'll rename it using edit_file.\nuser\n\nuser\nuser\nuser",
         "Now I'll rename it using edit_file."),
        ("Let me look at the files.\n</think>\n\n\nuser\nwork\nassistant",
         "Let me look at the files.\n</think>"),
        # A role word in a real reply stays.
        ("Pick one:\nuser\nadmin", "Pick one:\nuser\nadmin"),
        ("Roles:\nuser\nThe user role can read every file in the project.",
         "Roles:\nuser\nThe user role can read every file in the project."),
    ],
)  # fmt: skip
def test_strip_leaked_turns(text: str, expected: str) -> None:
    assert strip_leaked_turns(text) == expected


def test_loop_start_finds_where_a_loop_begins() -> None:
    lead = "Now I need to update api.py and jobs.py."
    looping = lead + "\nuser\n" * 150  # as Qwen3.5-4B-NPU did
    start = loop_start(looping)
    assert start is not None and looping[:start] == lead + "\nuser\n"
    assert loop_start("=" * 700) == 1
    assert loop_start("ab" * 250) is None  # too short to call it a loop
    prose = " ".join(f"line {n} says something different" for n in range(100))
    assert loop_start(prose) is None


def test_looping_stream_is_cut_off_and_closed() -> None:
    sent: list[int] = []

    def chunks():
        yield delta(content="Now I need to update the two files.")
        for n in range(10_000):  # far more than any reply; the client must stop
            sent.append(n)
            yield delta(content="\nuser\n")

    def handler(request: httpx.Request) -> httpx.Response:
        body = (sse(chunk) for chunk in chunks())
        return httpx.Response(200, content=body,
                              headers={"content-type": "text/event-stream"})  # fmt: skip

    reply = make_client(handler).chat([], model="m")

    assert reply.finish_reason == REPETITION
    # The loop is cut after its first "\nuser", and that leaked turn goes too.
    assert reply.content == "Now I need to update the two files."
    assert len(sent) < 300


def test_final_chunk_repair_is_opt_in() -> None:
    body = sse(
        delta(content="1, 2, 3,"), delta(content=" 4, 5..", finish_reason="stop")
    )
    shown: list[str] = []
    repaired = make_client(stream_response(body)).chat(
        [], model="m", on_text=shown.append, repair_final_chunk=True
    )
    assert repaired.content == "1, 2, 3, 4, 5."
    assert "".join(shown) == "1, 2, 3, 4, 5."
    plain = make_client(stream_response(body)).chat([], model="m")
    assert plain.content == "1, 2, 3, 4, 5.."


def test_debug_log_records_request_and_stream(tmp_path) -> None:
    log = tmp_path / "debug.log"
    client = LemonadeClient(
        "http://lemonade.test/v1",
        transport=httpx.MockTransport(
            stream_response(sse(delta(content="hi"), "[DONE]"))
        ),
        debug_log=log,
    )
    client.chat([{"role": "user", "content": "yo"}], model="m")
    text = log.read_text()
    assert ">>> REQUEST" in text and '"content": "yo"' in text
    assert "<<< RESPONSE" in text and "data: [DONE]" in text


# -- Qwen3.5: XML-style tool calls and thinking streamed as content -----------------


def test_parses_xml_style_tool_calls() -> None:
    text = (
        "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/a.py\n</parameter>\n"
        "<parameter=offset>\n20\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=edit_file>\n<parameter=old_text>\nx = 1\ny = 2\n"
        "</parameter>\n<parameter=replace_all>\ntrue\n</parameter>\n</function>\n"
        "</tool_call>"
    )
    first, second = parse_text_tool_calls(text)
    assert (first.name, first.arguments) == (
        "read_file",
        {"path": "src/a.py", "offset": 20},
    )
    assert second.arguments == {"old_text": "x = 1\ny = 2", "replace_all": True}
    assert strip_tool_call_text("Checking." + text) == "Checking."


def test_parses_an_xml_call_cut_off_at_the_end_of_the_stream() -> None:
    (call,) = parse_text_tool_calls(
        "<tool_call>\n<function=glob>\n<parameter=pattern>\n**/*.py"
    )
    assert (call.name, call.arguments) == ("glob", {"pattern": "**/*.py"})


def tool_schema(name: str, **types: Any) -> dict[str, Any]:
    properties = {key: {"type": kind} for key, kind in types.items()}
    parameters = {"type": "object", "properties": properties}
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


WRITE_FILE = tool_schema("write_file", path="string", content="string")
EDIT_FILE = tool_schema(
    "edit_file", path="string", old_text="string", new_text="string",
    replace_all="boolean",
)  # fmt: skip
READ_FILE = tool_schema("read_file", path="string", offset="integer")
TODO_WRITE = tool_schema("todo_write", todos="array")
TOOLS = [WRITE_FILE, EDIT_FILE, READ_FILE, TODO_WRITE]


def xml_call(name: str, **parameters: str) -> str:
    body = "".join(
        f"<parameter={key}>\n{value}\n</parameter>\n"
        for key, value in parameters.items()
    )
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


ROWS = "0,0,0,0,0,0,0,0\n" * 80  # 1,280 characters of one repeated line


@pytest.mark.parametrize(
    "call",
    [
        xml_call("write_file", path="zeros.csv", content=ROWS.rstrip("\n")),
        '<tool_call>\n{"name": "write_file", "arguments": {"path": "zeros.csv", '
        f'"content": {json.dumps(ROWS)}}}}}\n</tool_call>',
    ],
)
def test_a_tool_call_that_writes_repeated_lines_is_not_a_loop(call: str) -> None:
    # Was cut as a loop with finish_reason "repetition", and the call came
    # back as not valid JSON (#87). Streamed a line at a time, as the NPU does.
    chunks = [call[i : i + 16] for i in range(0, len(call), 16)]
    body = sse(*(delta(content=c) for c in chunks), delta(finish_reason="stop"))
    result = make_client(stream_response(body)).chat([], model="m", tools=TOOLS)
    assert result.finish_reason == "stop"
    (call_read,) = result.tool_calls
    assert call_read.parse_error is None
    assert call_read.arguments["content"].rstrip("\n") == ROWS.rstrip("\n")


def test_a_harmony_call_that_writes_repeated_lines_is_not_a_loop() -> None:
    text = (
        "<|channel|>analysis<|message|>Write the file.<|end|><|start|>assistant"
        "<|channel|>commentary to=functions.write_file <|constrain|>json<|message|>"
        + json.dumps({"path": "zeros.csv", "content": ROWS})
        + "<|call|>"
    )
    chunks = [text[i : i + 16] for i in range(0, len(text), 16)]
    body = sse(*(delta(content=c) for c in chunks), delta(finish_reason="stop"))
    result = make_client(stream_response(body)).chat([], model="gpt-oss-20b")
    assert result.finish_reason == "stop"
    (call,) = result.tool_calls
    assert call.arguments == {"path": "zeros.csv", "content": ROWS}


def test_a_loop_inside_a_tool_call_is_still_cut_when_it_runs_long() -> None:
    sent: list[int] = []

    def chunks():
        yield delta(content='<tool_call>\n{"name": "write_file", "arguments": ')
        yield delta(content='{"path": "x.csv", "content": "')
        for n in range(10_000):
            sent.append(n)
            yield delta(content="0,0,0,0\\n")

    def handler(request: httpx.Request) -> httpx.Response:
        body = (sse(chunk) for chunk in chunks())
        return httpx.Response(200, content=body,
                              headers={"content-type": "text/event-stream"})  # fmt: skip

    reply = make_client(handler).chat([], model="m", tools=TOOLS)
    assert reply.finish_reason == REPETITION
    assert 8000 // 9 < len(sent) < 1500  # past the longer window, not much more


def test_an_xml_call_cut_as_a_loop_is_cut_off() -> None:
    # Found in review: with no closing tags, the call read as whole, and a
    # write_file that looped wrote its first row over the file.
    sent: list[int] = []

    def chunks():
        yield delta(content="<tool_call>\n<function=write_file>\n<parameter=path>\n")
        yield delta(content="x.csv\n</parameter>\n<parameter=content>\nid,n\n")
        for n in range(10_000):
            sent.append(n)
            yield delta(content="0,0,0,0\n")

    def handler(request: httpx.Request) -> httpx.Response:
        body = (sse(chunk) for chunk in chunks())
        return httpx.Response(200, content=body,
                              headers={"content-type": "text/event-stream"})  # fmt: skip

    reply = make_client(handler).chat([], model="m", tools=TOOLS)
    assert reply.finish_reason == REPETITION
    (call,) = reply.tool_calls
    assert call.cut_off and call.parse_error == LOOPED_CALL
    assert len(sent) < 1500


def test_a_loop_after_a_whole_call_leaves_the_call_alone() -> None:
    whole = xml_call("read_file", path="a.py")
    body = sse(
        delta(content=whole),
        *(delta(content="\nuser\n") for _ in range(200)),
        delta(finish_reason="stop"),
    )
    reply = make_client(stream_response(body)).chat([], model="m", tools=TOOLS)
    assert reply.finish_reason == REPETITION
    (call,) = reply.tool_calls
    assert not call.cut_off and call.arguments == {"path": "a.py"}


def test_text_ends_inside_a_tool_call() -> None:
    assert _in_tool_call("I'll write it.\n<tool_call>\n<function=write_file>", False)
    assert not _in_tool_call("<tool_call>{}</tool_call>\nuser\nuser", False)
    assert not _in_tool_call("no call at all", False)
    harmony = '<|channel|>commentary to=functions.write_file <|message|>{"a'
    assert _in_tool_call(harmony, True)
    assert not _in_tool_call(harmony, False)  # text, in another model's reply
    assert not _in_tool_call(harmony + '"}<|call|>', True)
    assert not _in_tool_call("<|channel|>analysis<|message|>thinking", True)
    assert not _in_tool_call(
        "<|channel|>commentary to=functions.x <|message|>{}<|call|>"
        "<|start|>assistant<|channel|>final<|message|>done",
        True,
    )


@pytest.mark.parametrize(
    "content",
    ['{"debug": true, "name": null, "ports": [80, 443]}', "null", "1.10", "true",
     "[1, 2]", '"quoted"', "007"],
)  # fmt: skip
def test_xml_text_parameters_stay_as_written(content: str) -> None:
    # Read as JSON, a file's content reached write_file as a dict and was
    # written as Python's repr of it (#83).
    text = xml_call("write_file", path="config.json", content=content)
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {"path": "config.json", "content": content}
    assert json.loads(call.raw_arguments) == call.arguments
    text = xml_call("edit_file", path="a.py", old_text="X = 1", new_text=content)
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments["new_text"] == content


@pytest.mark.parametrize(
    "content",
    [
        # The issue's example: Qwen3.5 does not escape the tags in a value.
        (
            "Qwen3.5 ends a value with </parameter> and a call with </function>.\n"
            "Second line."
        ),
        # Each closing tag on a line of its own, then more of the file.
        "a\n</parameter>\n</function>\nb",
        # Hearth's own source, with a call's text in it.
        'TEXT = "<function=read_file>\\n</function>"\nEND = "</parameter>"',
        "</parameter>",
        "</function>",
    ],
)
def test_a_value_holding_a_closing_tag_is_written_whole(content: str) -> None:
    # Was written cut short at the first </parameter> or </function>, and the
    # tool reported success (#103).
    text = xml_call("write_file", path="notes.md", content=content)
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.parse_error is None
    assert call.arguments == {"path": "notes.md", "content": content}


def test_a_value_holding_a_closing_tag_streams_whole() -> None:
    content = "ends with </parameter> and </function>\nmore"
    text = xml_call("write_file", path="notes.md", content=content)
    result = chat_reply(delta(content=text), delta(finish_reason="stop"))
    (call,) = result.tool_calls
    assert call.arguments == {"path": "notes.md", "content": content}


def test_calls_still_end_at_their_closing_tags() -> None:
    # Two calls in one block, and the last value without its closing tag.
    text = (
        "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n"
        "</function>\n<function=write_file>\n<parameter=path>\nb.py\n</parameter>"
        "\n<parameter=content>\nx = 1\n</function>\n</tool_call>"
    )
    first, second = parse_text_tool_calls(text, TOOLS)
    assert first.arguments == {"path": "a.py"}
    assert second.arguments == {"path": "b.py", "content": "x = 1"}
    assert first.parse_error is None and second.parse_error is None


def test_a_call_split_inside_a_value_runs_nothing() -> None:
    # A value holding "</parameter></function><function=" can be read as two
    # calls. The second has text but no parameters, which shows the split was
    # wrong; the first, then, may be cut short, so neither runs.
    content = "x\n</parameter>\n</function>\n<function=read_file>\nz"
    text = xml_call("write_file", path="notes.md", content=content)
    calls = parse_text_tool_calls(text, TOOLS)
    assert calls and all(c.arguments == {} for c in calls)
    assert all(c.parse_error == UNCLEAR_XML for c in calls)


def test_calls_after_a_split_inside_a_value_run_nothing() -> None:
    # Found in review: calls read from the rest of the value came back
    # without an error and would have run.
    content = (
        "x\n</parameter>\n</function>\n<function=read_file>\nz\n</function>\n"
        "<function=bash>\n<parameter=command>\nrm x\n</parameter>\n</function>\n"
        "<function=read_file>\n<parameter=path>\nq"
    )
    text = xml_call("write_file", path="notes.md", content=content)
    calls = parse_text_tool_calls(text, TOOLS)
    assert [c.name for c in calls] == ["write_file", "read_file", "bash", "read_file"]
    assert all(c.arguments == {} and c.parse_error == UNCLEAR_XML for c in calls)


def test_a_value_holding_a_parameter_of_its_own_call_is_unclear() -> None:
    # Hearth's own tests hold "</parameter>\n<parameter=content>": read as a
    # second content, it replaced the first, and the file was written with
    # only its tail (found in review).
    content = (
        'TEXT = """\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\n'
        'x = 1\n"""\nEND = 1'
    )
    text = xml_call("write_file", path="notes.md", content=content)
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {} and call.parse_error == UNCLEAR_XML


def test_a_value_holding_a_parameter_the_tool_lacks_is_unclear() -> None:
    # Found in review: read as a separate offset, which write_file ignores,
    # the content ended at the first </parameter>.
    content = "x = 1\n</parameter>\n<parameter=offset>\n20\ny = 2"
    text = xml_call("write_file", path="t.py", content=content)
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {}
    assert call.parse_error == (
        f"{UNCLEAR_XML}, or a parameter has a name write_file does not have "
        "(offset): its parameters are content, path"
    )


LIVE_CONTEXT_NAMES = {
    "function": {
        "name": "home_homeassistant__GetLiveContext",
        "parameters": {"properties": {"area": {}, "domain": {}, "name": {}}},
    }
}


def test_a_name_no_value_comes_before_is_only_a_name_the_tool_lacks() -> None:
    # Qwen3.5-4B-NPU asking Home Assistant about a floor (#257): told that a
    # value may hold </parameter>, it sent the same call again.
    tool = "home_homeassistant__GetLiveContext"
    names_only = (
        f"a parameter has a name {tool} does not have (floor): "
        "its parameters are area, domain, name"
    )
    (call,) = parse_text_tool_calls(
        xml_call(tool, floor="upstairs"), [LIVE_CONTEXT_NAMES]
    )
    assert call.arguments == {} and call.parse_error == names_only
    # First, with a parameter the tool has after it: still only the name.
    text = xml_call(tool, floor="upstairs", domain="sensor")
    (call,) = parse_text_tool_calls(text, [LIVE_CONTEXT_NAMES])
    assert call.arguments == {} and call.parse_error == names_only
    # After another parameter, it may be text in that one's value.
    text = xml_call(tool, domain="sensor", floor="upstairs")
    (call,) = parse_text_tool_calls(text, [LIVE_CONTEXT_NAMES])
    assert call.parse_error == f"{UNCLEAR_XML}, or {names_only}"
    # Opening the block's second call, it may be text in the first's last value.
    first = xml_call(tool, area="Kitchen").removesuffix("</tool_call>")
    second = xml_call(tool, floor="upstairs").removeprefix("<tool_call>")
    calls = parse_text_tool_calls(first + second, [LIVE_CONTEXT_NAMES])
    assert calls[0].parse_error == UNCLEAR_XML
    assert calls[1].parse_error == f"{UNCLEAR_XML}, or {names_only}"


def test_a_models_usual_parameter_names_are_read_as_hearths() -> None:
    # Qwen3.5 on the NPU, as streamed: taken for a value that held a closing
    # tag, its edit was refused, and it sent the same call five times (#58).
    text = xml_call(
        "edit_file",
        file_path="inventory.py",
        old_content="PERISHABLE_RESTOCK_AT = 10",
        new_content="PERISHABLE_RESTOCK_AT = 5",
    )
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.parse_error is None
    assert call.arguments == {
        "path": "inventory.py",
        "old_text": "PERISHABLE_RESTOCK_AT = 10",
        "new_text": "PERISHABLE_RESTOCK_AT = 5",
    }
    assert call.note == (
        "(edit_file has no file_path, old_content, new_content: "
        "read as path, old_text, new_text.)"
    )


def test_an_alias_given_beside_its_name_is_not_read_as_it() -> None:
    # Which of the two was meant is not known: the call is sent back.
    text = xml_call("read_file", path="a.py", file_path="b.py")
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {} and call.note == ""
    assert call.parse_error == (
        f"{UNCLEAR_XML}, or a parameter has a name read_file does not have "
        "(file_path): its parameters are offset, path"
    )


def test_a_line_range_is_left_for_read_file_to_read() -> None:
    # Qwen3.5's names for a range of lines were refused as a value that may
    # hold a closing tag, before read_file could read them (#58).
    text = xml_call(
        "read_file", path="inventory.py", offset_start="550", offset_end="580"
    )
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.parse_error is None
    assert ReadFileTool().adapt(call.arguments)[0] == {
        "path": "inventory.py",
        "offset": 550,
        "limit": 31,
    }
    # A tool with no offset does not read a range: there the name is still
    # taken for a value that held a closing tag.
    text = xml_call("write_file", path="t.py", content="x", offset_start="5")
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {} and call.parse_error is not None


def test_rename_aliases_only_renames_what_the_tool_lacks() -> None:
    pairs = [("file_path", "a.py"), ("old_string", "x")]
    assert rename_aliases(pairs, {"path", "old_text"}) == (
        [("path", "a.py"), ("old_text", "x")],
        [("file_path", "path"), ("old_string", "old_text")],
    )
    # A tool that declares file_path itself keeps it.
    assert rename_aliases(pairs, {"file_path"}) == (pairs, [])
    assert alias_note("read_file", []) == ""


WRITE_A = (
    "<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n"
    "<parameter=content>\nx = 1\n</parameter>\n</function>"
)


def test_text_after_a_call_without_its_closing_block_tag_is_not_content() -> None:
    # Found in review: the reply left out </tool_call>, and the prose after
    # the call was written into the file. Which tag ends the call is not
    # known, so it does not run.
    (call,) = parse_text_tool_calls(WRITE_A + "\nI wrote the file.", TOOLS)
    assert call.arguments == {} and call.parse_error == UNCLEAR_XML


def test_a_new_block_after_a_call_without_its_closing_tag_is_a_new_call() -> None:
    # Found in review: the next call was written into the first one's file.
    text = (
        WRITE_A + "\n<tool_call>\n<function=read_file>\n<parameter=path>\nb.py\n"
        "</parameter>\n</function>\n</tool_call>"
    )
    first, second = parse_text_tool_calls(text, TOOLS)
    assert (first.name, first.arguments) == (
        "write_file",
        {"path": "a.py", "content": "x = 1"},
    )
    assert (second.name, second.arguments) == ("read_file", {"path": "b.py"})
    assert first.parse_error is None and second.parse_error is None


def test_text_before_the_first_parameter_is_unclear() -> None:
    text = (
        "<tool_call>\n<function=write_file>\nstray\n<parameter=path>\na.py\n"
        "</parameter>\n</function>\n</tool_call>"
    )
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {} and call.parse_error == UNCLEAR_XML


def test_a_value_holding_a_closing_tag_cut_off_is_still_cut_off() -> None:
    # The last value has no closing tag of its own: the one in it is content.
    text = (
        "<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>"
        "\n<parameter=content>\nsays </parameter> and </function> then"
    )
    (call,) = parse_text_tool_calls(text, TOOLS, cut_short=True)
    assert call.cut_off and call.parse_error == CUT_OFF


def read_file_call(path: str) -> str:
    return xml_call("read_file", path=path)


BASH = tool_schema("bash", command="string")
# What a file about tool calls holds: an example that must not run.
EXAMPLE = xml_call("bash", command="rm -rf build")


def json_call(name: str, **arguments: str) -> str:
    call = json.dumps({"name": name, "arguments": arguments})
    return f"<tool_call>\n{call}\n</tool_call>"


def streamed(text: str) -> str:
    """What the user sees of a reply that comes in small pieces."""
    shown = ToolCallTextFilter()
    return "".join(shown.feed(char) for char in text) + shown.flush()


@pytest.mark.parametrize("cut_short", [False, True])
@pytest.mark.parametrize(
    ("name", "key", "value"),
    [
        (
            "write_file",
            "content",
            "Qwen writes a call between `<tool_call>` and `</tool_call>` tags.\nMore.",
        ),
        ("bash", "command", "grep -rn '</tool_call>' src/ | head"),
        ("write_file", "content", "</tool_call>"),
        ("write_file", "content", "a </tool_call>\n</tool_call>\nb"),
    ],
)
def test_a_value_holding_the_blocks_closing_tag_is_read_whole(
    name: str, key: str, value: str, cut_short: bool
) -> None:
    # Was cut at the first </tool_call> and run, and the rest became the
    # reply's text (#490).
    text = xml_call(name, **{key: value}) + "\nDone."
    (call,) = parse_text_tool_calls(text, [*TOOLS, BASH], cut_short)
    assert (call.name, call.arguments) == (name, {key: value})
    assert call.parse_error is None and not call.cut_off
    assert strip_tool_call_text(text) == streamed(text).strip() == "Done."
    # So are two of them in one reply.
    calls = parse_text_tool_calls(text + text, [*TOOLS, BASH], cut_short)
    assert [c.arguments for c in calls] == [{key: value}] * 2
    assert all(c.parse_error is None for c in calls)


@pytest.mark.parametrize(
    "content",
    [
        f"First:\n{read_file_call('a.py')}\nThen:\n{EXAMPLE}\nEnd.",
        f"One:\n{EXAMPLE}\nEnd.",
        f"{EXAMPLE}",
        "As JSON:\n" + json_call("bash", command="rm -rf build") + "\nEnd.",
        "As Python:\n<tool_call>\nbash(command='rm')\n</tool_call>\nEnd.",
        # The end of a call, and no start.
        "x\n</parameter>\n</function>\n</tool_call>\nmore",
        f"x\n</parameter>\n</function>\n</tool_call>\n{EXAMPLE}\nmore",
    ],
)
def test_an_example_call_in_a_value_does_not_run(content: str) -> None:
    # write_file wrote the content up to the example's end, and the next
    # example ran as a bash call of its own (#490).
    text = xml_call("write_file", path="notes.md", content=content)
    calls = parse_text_tool_calls(text, [*TOOLS, BASH])
    assert calls[0].name == "write_file"
    assert all(c.arguments == {} and c.parse_error == UNCLEAR_END for c in calls)
    # Cut short after an example, the call is not whole either.
    if content.startswith(("First", "One")):
        cut = text[: text.rindex(EXAMPLE) + len(EXAMPLE) + 2]
        calls = parse_text_tool_calls(cut, [*TOOLS, BASH], cut_short=True)
        assert calls and all(c.parse_error for c in calls)


def test_an_example_call_in_a_json_calls_string_does_not_run() -> None:
    # The JSON ended at the first </tool_call>, and was sent back as not
    # valid, but the second example in it ran (#490).
    example = EXAMPLE.replace("\n", "")
    content = f"a {example} b {example} c"
    text = json_call("write_file", path="n.md", content=content)
    (call,) = parse_text_tool_calls(text, [*TOOLS, BASH])
    assert call.arguments == {"path": "n.md", "content": content}
    assert call.parse_error is None and streamed(text) == ""
    # Not valid JSON, as with new lines in the string: nothing in it runs.
    broken = f'<tool_call>\n{{"name": "write_file", "content": "{EXAMPLE} {EXAMPLE}"}}'
    (call,) = parse_text_tool_calls(broken + "\n</tool_call>", [*TOOLS, BASH])
    assert call.name == "write_file" and "not valid JSON" in (call.parse_error or "")


def test_a_call_cut_off_after_a_closing_tag_in_its_value_is_cut_off() -> None:
    # The </tool_call> in the value made it look whole (#490).
    text = xml_call("write_file", path="a.md", content="ends at `</tool_call>` tags")
    for end in ("</tool_call>", "</tool_call>` ta"):
        cut = text[: text.index(end) + len(end)]
        (call,) = parse_text_tool_calls(cut, TOOLS, cut_short=True)
        assert call.cut_off and call.parse_error == CUT_OFF


def test_a_call_without_its_end_runs_only_when_nothing_follows() -> None:
    unended = "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</tool_call>"
    (call,) = parse_text_tool_calls(unended, TOOLS)
    assert call.arguments == {"path": "a.py"} and call.parse_error is None
    # Otherwise the </tool_call> may be text in the value.
    for after in ("\nI'll read it.", "\n" + read_file_call("b.py")):
        calls = parse_text_tool_calls(unended + after, TOOLS)
        assert all(c.parse_error == UNCLEAR_END for c in calls)
    # A closing tag that comes twice is not text after the call.
    (call,) = parse_text_tool_calls(unended + "\n</tool_call>\n", TOOLS)
    assert call.parse_error is None


def test_a_bare_value_holding_its_own_closing_tag_is_read_whole() -> None:
    # The content was written as "<entry><content>hello" (#490).
    content = "<entry><content>hello</content></entry>"
    text = (
        "<tool_call>\n<function=write_file>\n<path>\na.xml\n</path>\n"
        f"<content>\n{content}\n</content>\n</function>\n</tool_call>"
    )
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {"path": "a.xml", "content": content}
    assert call.parse_error is None


def test_xml_parameters_of_other_types_are_still_read_as_json() -> None:
    (call,) = parse_text_tool_calls(xml_call("read_file", path="7", offset="20"), TOOLS)
    assert call.arguments == {"path": "7", "offset": 20}
    text = xml_call("edit_file", path="a.py", replace_all="true")
    assert parse_text_tool_calls(text, TOOLS)[0].arguments["replace_all"] is True
    todos = '[{"content": "read it", "status": "pending"}]'
    (call,) = parse_text_tool_calls(xml_call("todo_write", todos=todos), TOOLS)
    assert call.arguments == {"todos": [{"content": "read it", "status": "pending"}]}
    # What is not valid JSON stays text for the tool to refuse or put right.
    text = xml_call("edit_file", path="a.py", replace_all="False")
    assert parse_text_tool_calls(text, TOOLS)[0].arguments["replace_all"] == "False"


def test_a_parameter_opened_with_its_bare_name_is_read() -> None:
    # Qwen3.5 on the NPU, as streamed: <path> where <parameter=path> belongs.
    # Its read_file came back with no arguments, a step lost each time (#140).
    text = (
        "<tool_call>\n<function=read_file>\n<path>\n"
        "C:\\work\\test_parse.py\n</parameter>\n</function>\n</tool_call>"
    )
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {"path": "C:\\work\\test_parse.py"}
    # Closed with its own name too, and read by type like any parameter.
    text = (
        "<tool_call>\n<function=read_file>\n<path>\na.py\n</path>\n"
        "<offset>\n20\n</offset>\n</function>\n</tool_call>"
    )
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {"path": "a.py", "offset": 20}
    # A made-up tool: any tool's parameter names count.
    text = (
        "<tool_call>\n<function=create_file>\n<path>\nb.py\n</parameter>\n</function>"
    )
    assert parse_text_tool_calls(text, TOOLS)[0].arguments == {"path": "b.py"}


def test_bare_names_in_a_well_formed_call_stay_text() -> None:
    # A file's content can hold tags named like parameters.
    content = "<content>\n<path>x</path>\n</content>"
    text = xml_call("write_file", path="a.xml", content=content)
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {"path": "a.xml", "content": content}
    # Nor is a tag the tool does not declare read as a parameter.
    text = "<tool_call>\n<function=read_file>\n<file>\na.py\n</parameter>\n</function>"
    assert parse_text_tool_calls(text, TOOLS)[0].arguments == {}


def test_a_bare_call_keeps_tags_in_a_value_as_text() -> None:
    # Ended where <path> opened, the content was "<root>", and the path the
    # x of <path>x</path>: the wrong file written, with no error.
    text = (
        "<tool_call>\n<function=write_file>\n<path>\na.xml\n</parameter>\n"
        "<content>\n<root>\n<path>x</path>\n</root>\n</parameter>\n</function>\n"
        "</tool_call>"
    )
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {
        "path": "a.xml",
        "content": "<root>\n<path>x</path>\n</root>",
    }
    # A value that holds its own closing tag and then another name: where it
    # ends is not known, and the part before the tag was written (#490).
    text = (
        "<tool_call>\n<function=write_file>\n<path>\na.xml\n</parameter>\n"
        "<content>\n<content>a</content>\n<path>y</path>\n</parameter>\n</function>"
    )
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {} and call.parse_error == UNCLEAR_XML


def test_xml_values_of_a_made_up_tool_go_by_the_parameter_name() -> None:
    # create_file is no tool, but the agent may run write_file in its place.
    text = xml_call("create_file", path="a.json", content="[1, 2]", offset="3")
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {"path": "a.json", "content": "[1, 2]", "offset": 3}
    # A parameter that no tool has is read as it always was.
    (call,) = parse_text_tool_calls(xml_call("create_file", lines="[1, 2]"), TOOLS)
    assert call.arguments == {"lines": [1, 2]}


def test_tool_schemas_from_an_editor_can_be_anything() -> None:
    nullable = {"content": {"type": ["string", "null"]}, "depth": {"type": "integer"}}
    tools: list[Any] = [
        None,
        {"function": 3},
        {"function": {"name": "odd", "parameters": []}},
        {"function": {"name": "other", "parameters": {"properties": "none"}}},
        {"function": {"name": "save", "parameters": {"properties": nullable}}},
    ]
    (call,) = parse_text_tool_calls(xml_call("save", content="null", depth="2"), tools)
    assert call.arguments == {"content": "null", "depth": 2}


@pytest.mark.parametrize(
    "spec",
    [
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
        {"oneOf": [{"type": "null"}, {"type": "string", "maxLength": 9000}]},
        {"enum": ["null", "true"]},
    ],
)
def test_a_string_can_be_declared_in_more_ways_than_one(spec: dict) -> None:
    # What editors and pydantic send for a string that may be left out.
    save = {"function": {"name": "save", "parameters": {"properties": {"text": spec}}}}
    (call,) = parse_text_tool_calls(xml_call("save", text="null"), [save])
    assert call.arguments == {"text": "null"}


@pytest.mark.parametrize(
    "spec",
    [
        {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        {"anyOf": "string"},
        {"enum": [1, 2]},
        {"enum": []},
        {"type": "integer", "enum": ["1"]},
    ],
)
def test_what_is_not_declared_a_string_is_read_as_json(spec: dict) -> None:
    save = {"function": {"name": "save", "parameters": {"properties": {"n": spec}}}}
    (call,) = parse_text_tool_calls(xml_call("save", n="1"), [save])
    assert call.arguments == {"n": 1}


# Home Assistant's, as its MCP server sends it (#160).
LIVE_CONTEXT = {
    "type": "function",
    "function": {
        "name": "home_homeassistant__GetLiveContext",
        "parameters": {
            "type": "object",
            "properties": {
                "domain": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ]
                },
                "area": {"type": "string"},
            },
        },
    },
}


@pytest.mark.parametrize(
    ("written", "read"),
    [
        ('["light"]', ["light"]),
        ('["light", "sensor"]', ["light", "sensor"]),
        ("light", "light"),
        ('"light"', '"light"'),
        ("[light", "[light"),
        ("12", "12"),  # a number where the tool takes no number is text
        ('{"a": 1}', '{"a": 1}'),  # and so is an object where it takes none
    ],
)
def test_a_list_for_a_parameter_that_takes_text_or_a_list_is_a_list(
    written: str, read: Any
) -> None:
    # Kept as text, ["light"] matched no domain of the house (#256).
    tool = "home_homeassistant__GetLiveContext"
    (call,) = parse_text_tool_calls(xml_call(tool, domain=written), [LIVE_CONTEXT])
    assert call.arguments == {"domain": read}
    assert json.loads(call.raw_arguments) == call.arguments
    # Where the tool takes only text, the value stays as written (#83).
    (call,) = parse_text_tool_calls(xml_call(tool, area=written), [LIVE_CONTEXT])
    assert call.arguments == {"area": written}


@pytest.mark.parametrize(
    "spec",
    [
        {"type": ["string", "object"]},
        {"oneOf": [{"type": "object"}, {"type": "string"}]},
        {"anyOf": [{"type": "null"}, {"anyOf": [{"type": "string"}, {"type": "object"}]}]},
    ],
)  # fmt: skip
def test_an_object_for_a_parameter_that_takes_text_or_an_object_is_one(
    spec: dict,
) -> None:
    save = {"function": {"name": "save", "parameters": {"properties": {"v": spec}}}}
    (call,) = parse_text_tool_calls(xml_call("save", v='{"a": [1]}'), [save])
    assert call.arguments == {"v": {"a": [1]}}
    (call,) = parse_text_tool_calls(xml_call("save", v='["a"]'), [save])
    assert call.arguments == {"v": '["a"]'}  # it takes no list


def test_a_streamed_xml_call_is_read_with_the_tools_of_the_request() -> None:
    body = sse(
        delta(content="Write the config.\n</think>\n\n"),
        delta(content=xml_call("write_file", path="c.json", content='{"a": null}')),
        delta(finish_reason="stop"),
    )
    result = make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", tools=[WRITE_FILE]
    )
    (call,) = result.tool_calls
    assert call.arguments == {"path": "c.json", "content": '{"a": null}'}
    assert not call.cut_off and call.parse_error is None


def chat_reply(*chunks: dict | str, model: str = "Qwen3.5-4B-NPU") -> Any:
    return make_client(stream_response(sse(*chunks, "[DONE]"))).chat(
        [], model=model, tools=TOOLS
    )


CUT_OFF_XML = (
    "<tool_call>\n<function=write_file>\n<parameter=path>\nbig.py\n</parameter>\n"
    "<parameter=content>\ndef a():\n    return 1\n\n\ndef b():\n    retu"
)


def test_an_xml_call_cut_off_by_the_token_limit_is_marked() -> None:
    # It reads as a whole call, and write_file wrote the first part of the
    # file over all of it (#84).
    result = chat_reply(delta(content=CUT_OFF_XML), delta(finish_reason="length"))
    (call,) = result.tool_calls
    assert call.name == "write_file" and call.arguments["path"] == "big.py"
    assert call.cut_off and call.parse_error == CUT_OFF
    assert result.finish_reason == "length"


def test_only_the_last_call_of_a_reply_can_be_cut_off() -> None:
    whole = xml_call("read_file", path="a.py")
    result = chat_reply(
        delta(content=whole + "\n" + CUT_OFF_XML), delta(finish_reason="length")
    )
    first, second = result.tool_calls
    assert not first.cut_off and first.parse_error is None
    assert second.cut_off


def test_a_closing_tag_in_the_content_does_not_make_a_cut_off_call_whole() -> None:
    # This project's own files hold "</function>", and tests hold whole calls.
    text = (
        "<tool_call>\n<function=write_file>\n<parameter=path>\nt.py\n</parameter>\n"
        "<parameter=content>\nCLOSE = '</function>'\n"
        "CALL = '<function=read_file><parameter=path>a</parameter></function>'\nx ="
    )
    result = chat_reply(delta(content=text), delta(finish_reason="length"))
    assert result.tool_calls[0].name == "write_file"
    assert result.tool_calls and all(call.cut_off for call in result.tool_calls)


def test_a_bare_call_cut_off_by_the_token_limit_is_marked() -> None:
    # Parameters opened with their bare names (#140) are read by another
    # pattern; a closing tag in the content must not make the call whole.
    text = (
        "<tool_call>\n<function=write_file>\n<path>\nt.py\n</parameter>\n"
        "<content>\nCLOSE = '</function>'\nmore ="
    )
    (call,) = parse_text_tool_calls(text, TOOLS, cut_short=True)
    assert call.arguments["path"] == "t.py"
    assert call.cut_off and call.parse_error == CUT_OFF
    # Closed with </parameter> or with its own name, it is whole, though the
    # reply stopped before </tool_call>.
    for close in ("</parameter>", "</content>"):
        whole = (
            "<tool_call>\n<function=write_file>\n<path>\nt.py\n</parameter>\n"
            f"<content>\nx = 1\n{close}\n</function>"
        )
        (call,) = parse_text_tool_calls(whole, TOOLS, cut_short=True)
        assert not call.cut_off and call.arguments["content"] == "x = 1"


@pytest.mark.parametrize(
    "start_of_next",
    ["\n<function=wri", "\n</tool_call>\n<tool_call>\n<function=write_fi",
     "\n</tool_call>\n<tool_call>\n{\"na"],
)  # fmt: skip
def test_a_whole_call_before_the_one_cut_off_still_runs(start_of_next: str) -> None:
    # The limit came in the name of the next call, which reads as no call:
    # the one before it is the last there is, and nothing of it is missing.
    whole = xml_call("read_file", path="a.py").removesuffix("\n</tool_call>")
    result = chat_reply(
        delta(content=whole + start_of_next), delta(finish_reason="length")
    )
    (call,) = result.tool_calls
    assert call.name == "read_file" and not call.cut_off and call.parse_error is None


def test_a_structured_call_made_from_cut_off_text_is_marked() -> None:
    # The NPU backend sends a call as text and then as a structured call.
    # One made from text that stopped short has arguments that parse.
    part = {"index": 0, "id": "-", "function": {"name": "write_file"}}
    part["function"]["arguments"] = '{"path": "big.py", "content": "def a():"}'  # type: ignore[index]
    result = chat_reply(
        delta(content=CUT_OFF_XML), delta(tool_calls=[part], finish_reason="length")
    )
    (call,) = result.tool_calls
    assert call.cut_off and call.parse_error == CUT_OFF
    # Text that was whole leaves the call as it is.
    result = chat_reply(
        delta(content=xml_call("write_file", path="big.py", content="def a():")),
        delta(tool_calls=[part], finish_reason="length"),
    )
    assert not result.tool_calls[0].cut_off


def test_a_streamed_call_with_a_slip_runs_with_a_note() -> None:
    part = {"index": 0, "id": "c1", "function": {"name": "read_file"}}
    part["function"]["arguments"] = '{"path": "a.txt",}'  # type: ignore[index]
    result = chat_reply(delta(tool_calls=[part], finish_reason="tool_calls"), model="m")
    (call,) = result.tool_calls
    assert call.arguments == {"path": "a.txt"} and call.parse_error is None
    assert "the comma before }" in call.note
    # What goes back into the conversation, and to hearth serve's editor, is
    # the repaired call.
    assert json.loads(call.raw_arguments) == call.arguments
    assert call.to_message()["function"]["arguments"] == '{"path": "a.txt"}'
    # Cut off at the token limit, it may not be whole: not repaired, not run.
    result = chat_reply(delta(tool_calls=[part], finish_reason="length"), model="m")
    (call,) = result.tool_calls
    assert call.cut_off and call.parse_error == CUT_OFF and call.note == ""


def npu_reply(text: str, written: int | None, max_tokens: int = 200) -> Any:
    """A reply as the NPU backend ends one: "stop", then the usage alone."""
    usage = {"choices": [{"index": 0, "delta": {}, "finish_reason": None}]}
    if written is not None:
        usage["usage"] = {"prompt_tokens": 1806, "completion_tokens": written}
    body = sse(delta(content=text, finish_reason="stop"), usage, "[DONE]")
    return make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", tools=TOOLS, max_tokens=max_tokens
    )


def test_a_reply_that_used_every_token_is_cut_off_whatever_it_says() -> None:
    # Recorded on the NPU (#107): with max_tokens 200, a write_file cut off in
    # its content ended with finish_reason "stop" and completion_tokens 200,
    # and no structured call followed. The file was written with its first
    # few functions only.
    result = npu_reply(CUT_OFF_XML, written=200)
    (call,) = result.tool_calls
    assert call.name == "write_file"
    assert call.cut_off and call.parse_error == CUT_OFF
    assert result.finish_reason == "length"
    # Fewer tokens than allowed: the reply ended where the model ended it.
    whole = xml_call("read_file", path="a.py")
    result = npu_reply(whole, written=40)
    assert not result.tool_calls[0].cut_off and result.finish_reason == "stop"
    # With no count to go by, "stop" is taken at its word, as before.
    assert not npu_reply(CUT_OFF_XML, written=None).tool_calls[0].cut_off


def llamacpp_end(finish_reason: str, cached: int, read: int, written: int) -> dict:
    """The last chunk of a reply as Lemonade's llama.cpp backend sends it (#29,
    b12633): no usage, but llama-server's own timings."""
    return {
        "choices": [{"finish_reason": finish_reason, "index": 0, "delta": {}}],
        "object": "chat.completion.chunk",
        "timings": {"cache_n": cached, "prompt_n": read, "prompt_ms": 255.86,
                    "prompt_per_second": 164.15, "predicted_n": written,
                    "predicted_ms": 2470.59, "predicted_per_second": 17.4},
    }  # fmt: skip


def test_llamacpp_timings_give_the_token_counts() -> None:
    # Without them a cut-off call was never asked for again and the token line
    # read 0 (#261). Of the prompt, cache_n was kept from the request before.
    end = llamacpp_end("stop", cached=2239, read=42, written=44)
    result = chat_reply(delta(content="There are 4."), end, model="Qwen3.5-4B-GGUF")
    assert result.usage == {
        "prompt_tokens": 2281,
        "completion_tokens": 44,
        "prompt_tokens_details": {"cached_tokens": 2239},
    }
    # A usage object, where the server sends one, is taken as it is.
    usage = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
    result = chat_reply(delta(content="Hi"), llamacpp_end("stop", 0, 9, 3), usage)
    assert result.usage == {"prompt_tokens": 10, "completion_tokens": 2}
    # A llama-server older than cache_n: all of the prompt was read.
    end = llamacpp_end("stop", 0, read=120, written=3)
    del end["timings"]["cache_n"]
    assert chat_reply(delta(content="Hi"), end).usage["prompt_tokens"] == 120
    # Timings without the counts give none.
    del end["timings"]["predicted_n"]
    assert chat_reply(delta(content="Hi"), end).usage == {}


def test_a_json_call_cut_off_by_the_token_limit_is_marked() -> None:
    text = '<tool_call>\n{"name": "write_file", "arguments": {"path": "a.py", "con'
    result = chat_reply(delta(content=text), delta(finish_reason="length"), model="m")
    (call,) = result.tool_calls
    assert call.cut_off and call.parse_error == CUT_OFF
    # So is a structured call whose arguments stop in the middle.
    part = {"index": 0, "id": "c1", "function": {"name": "write_file"}}
    part["function"]["arguments"] = '{"path": "a.py", "content": "def a'  # type: ignore[index]
    result = chat_reply(delta(tool_calls=[part], finish_reason="length"), model="m")
    assert result.tool_calls[0].cut_off


@pytest.mark.parametrize(
    ("text", "finish"),
    [
        # A stream that ends without the closing tags, as before.
        (CUT_OFF_XML, "stop"),
        # A call that was closed before the limit; the limit cut what followed.
        (xml_call("read_file", path="a.py") + "\nNow I will", "length"),
        # Only the outer closing tag is missing: nothing of the call is.
        (xml_call("read_file", path="a.py").removesuffix("\n</tool_call>"), "length"),
        ('<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}', "length"),
    ],
)
def test_a_complete_call_is_not_taken_for_cut_off(text: str, finish: str) -> None:
    result = chat_reply(delta(content=text), delta(finish_reason=finish))
    (call,) = result.tool_calls
    assert not call.cut_off and call.parse_error is None


def test_split_thinking() -> None:
    assert split_thinking("plan it\n</think>\n\nanswer", opened=True) == (
        "plan it",
        "\n\nanswer",
    )
    assert split_thinking("<think>a</think>b") == ("a", "b")
    assert split_thinking("\n<think>a</think>b") == ("a", "b")
    assert split_thinking("no thinking here") == ("", "no thinking here")
    assert split_thinking("no thinking here", opened=True) == ("", "no thinking here")


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>{"name": "grep", "arguments": {"pattern": "</think>"}}</tool_call>',
        "The tag that ends thinking is </think>.",
        "a <think>b</think> c",
    ],
)
def test_a_think_tag_not_at_the_start_is_text(text: str) -> None:
    # Took everything before it for thinking, whatever the model (#88).
    assert split_thinking(text) == ("", text)


def test_a_model_that_does_not_think_keeps_a_think_tag_in_its_call() -> None:
    # Was split in the middle: the call was lost and the reply became
    # '"}}</tool_call>' (#88).
    text = (
        '<tool_call>{"name": "grep", "arguments": {"pattern": "</think>"}}</tool_call>'
    )
    shown: list[str] = []
    thoughts: list[str] = []
    result = make_client(stream_response(sse(delta(content=text), "[DONE]"))).chat(
        [], model="m", tools=TOOLS, on_text=shown.append, on_reasoning=thoughts.append
    )
    (call,) = result.tool_calls
    assert (call.name, call.arguments) == ("grep", {"pattern": "</think>"})
    assert result.content == "" and result.reasoning == "" and not thoughts
    # An answer that names the tag is the answer, as it was shown.
    answer = "Thinking ends at </think>, then the answer."
    result = make_client(stream_response(sse(delta(content=answer), "[DONE]"))).chat(
        [], model="m", on_text=shown.append
    )
    assert result.content == answer and result.reasoning == ""
    assert "".join(shown) == answer


def test_streamed_thinking_then_xml_call_becomes_a_tool_call() -> None:
    # The shape Qwen3.5-4B-NPU streams through Lemonade.
    body = sse(
        delta(content="I should use glob to find the files.\n</think>\n\n"),
        delta(content="<tool_call>\n<function=glob>\n<parameter=pattern>\n"),
        delta(content="tests/test_*.py\n</parameter>\n</function>\n</tool_call>\n",
              finish_reason="stop"),
    )  # fmt: skip
    shown: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", on_text=shown.append
    )
    (call,) = result.tool_calls
    assert (call.name, call.arguments) == ("glob", {"pattern": "tests/test_*.py"})
    assert result.content == ""
    assert result.reasoning == "I should use glob to find the files."
    assert "<function=" not in "".join(shown)


def test_thinking_filter_splits_at_a_tag_cut_across_chunks() -> None:
    thinking_filter = ThinkingFilter(opened=True)
    pieces = [
        thinking_filter.feed(p) for p in ("plan <b", "> it\n</thi", "nk>\n\nDone", ".")
    ]
    assert "".join(thinking for thinking, _ in pieces) == "plan <b> it\n"
    assert "".join(answer for _, answer in pieces) == "\n\nDone."
    assert thinking_filter.flush() == ("", "")

    unfinished = ThinkingFilter(opened=True)
    assert unfinished.feed("still thinking </th") == ("still thinking ", "")
    assert unfinished.flush() == ("</th", "")


def test_thinking_filter_finds_a_think_tag_at_the_start() -> None:
    tagged = ThinkingFilter()
    pieces = [tagged.feed(p) for p in ("\n<thi", "nk>plan", " it</think>Done")]
    assert pieces == [("", ""), ("plan", ""), (" it", "Done")]

    # Anything else at the start is the answer, and so is a tag further on.
    plain = ThinkingFilter()
    assert plain.feed("<") == ("", "")
    assert plain.feed("b>Bold</b> and <think>") == ("", "<b>Bold</b> and <think>")
    assert plain.feed("</think>") == ("", "</think>")

    cut_short = ThinkingFilter()
    assert cut_short.feed("<thi") == ("", "")
    assert cut_short.flush() == ("", "<thi")


def test_a_think_tag_streams_apart_from_the_answer_on_any_model() -> None:
    body = sse(delta(content="<think>Greet"), delta(content=" them.</think>Hello!"))
    shown: list[str] = []
    thoughts: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="m", on_text=shown.append, on_reasoning=thoughts.append
    )
    assert ("".join(thoughts), "".join(shown)) == ("Greet them.", "Hello!")
    assert (result.reasoning, result.content) == ("Greet them.", "Hello!")


def test_a_think_tag_after_the_thinking_is_left_alone() -> None:
    assert split_thinking("a</think>b</think>c", opened=True) == ("a", "b</think>c")
    # Editing this very file: the tag is in the call's arguments.
    body = sse(
        delta(
            content="Fix the constant.\n</think>\n\n<tool_call>\n<function=edit_file>"
        ),
        delta(content="\n<parameter=old_text>\nCLOSE = '</think>'\n</parameter>\n"),
        delta(content="</function>\n</tool_call>", finish_reason="stop"),
    )
    thoughts: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", on_reasoning=thoughts.append
    )
    (call,) = result.tool_calls
    assert call.arguments == {"old_text": "CLOSE = '</think>'"}
    assert result.reasoning == "".join(thoughts).strip() == "Fix the constant."


def test_only_qwen35_on_the_npu_opens_with_thinking() -> None:
    assert thinks_first("Qwen3.5-4B-NPU")
    assert not thinks_first("Qwen3.5-4B-GGUF")  # llama.cpp separates it itself
    assert not thinks_first("Qwen3-4B-Instruct-2507-NPU")


def test_qwen35_thinking_streams_apart_from_the_answer() -> None:
    body = sse(
        delta(content="The port is in config.toml"),
        delta(content=".\n</th"),
        delta(content="ink>\n\nIt listens"),
        delta(content=" on 8417.", finish_reason="stop"),
    )
    shown: list[str] = []
    thoughts: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", on_text=shown.append, on_reasoning=thoughts.append
    )
    assert "".join(thoughts) == "The port is in config.toml.\n"
    assert "".join(shown) == "\n\nIt listens on 8417."
    assert result.content == "It listens on 8417."
    assert result.reasoning == "The port is in config.toml."


def test_thinking_that_never_closes_is_the_reply() -> None:
    # Qwen3.5-4B-NPU sometimes derails before it writes </think>.
    body = sse(
        delta(content="Now I'll rename it using edit_file."),
        delta(content="\nuser\n\nuser\nuser", finish_reason="stop"),
    )
    shown: list[str] = []
    thoughts: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", on_text=shown.append, on_reasoning=thoughts.append
    )
    # It streamed once, as thinking, and the agent gets it as the reply.
    assert "".join(thoughts).startswith("Now I'll rename it using edit_file.")
    assert shown == []
    assert result.content == "Now I'll rename it using edit_file."
    assert result.reasoning == ""


@pytest.mark.parametrize("size", [1, 5, 1000])
@pytest.mark.parametrize(("start", "model"), [("", "Qwen3.5-4B-NPU"), ("<think>", "m")])
def test_an_answer_after_thinking_that_names_a_tool_call_is_shown(
    start: str, model: str, size: int
) -> None:
    # All from the tag on was hidden, </think> and the answer too (#508).
    thinking = "A sum: no `<tool_call>` is needed."
    call = json_call("write_file", content="a <think>b</think> c")
    text = f"{start}{thinking}</think>2 + 2 = 4.{call}"
    reply, shown, thought = read_in_pieces(text, size, model)
    assert (thought, shown) == (thinking, "2 + 2 = 4.")
    assert (reply.reasoning, reply.content) == (thinking, "2 + 2 = 4.")
    assert [c.arguments for c in reply.tool_calls] == [
        {"content": "a <think>b</think> c"}
    ]


@pytest.mark.parametrize("size", [1, 5, 1000])
def test_a_call_in_thinking_is_shown_only_if_the_thinking_ends(size: int) -> None:
    text = f"Let me build.\n{EXAMPLE}\nThen I will look."
    reply, shown, thought = read_in_pieces(
        f"{text}</think>Done.", size, "Qwen3.5-4B-NPU"
    )
    assert (thought, shown, reply.tool_calls) == (text, "Done.", [])
    # Without </think> it is a real call, and is run.
    reply, shown, thought = read_in_pieces(text, size, "Qwen3.5-4B-NPU")
    assert [c.name for c in reply.tool_calls] == ["bash"]
    assert (thought, shown) == ("Let me build.\nThen I will look.", "")


@pytest.mark.parametrize(
    ("first", "options"),
    [
        # The server took the thinking out itself.
        (delta(reasoning_content="Greet them."), None),
        # Thinking was turned off for the request.
        (delta(), {"enable_thinking": False}),
    ],
)
def test_qwen35_reply_without_thinking_streams_as_the_answer(
    first: dict, options: dict | None
) -> None:
    body = sse(first, delta(content="Hello"), delta(content=" there."))
    shown: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", on_text=shown.append, options=options
    )
    assert shown == ["Hello", " there."]
    assert result.content == "Hello there."


def test_qwen35_with_tools_thinks_even_when_thinking_is_off() -> None:
    # Recorded from Qwen3.5-4B-NPU with enable_thinking false: shorter
    # thinking, still closed by </think>, and sometimes the tag alone.
    tool = {"type": "function", "function": {"name": "read_file", "parameters": {}}}
    for stream, thinking in (
        (("I can see the requirement on line 6.\n</th", "ink>\n\n**Python"), True),
        (("</think>\n\n**Python",), False),
    ):
        body = sse(
            *(delta(content=part) for part in stream), delta(content=" >= 3.13**")
        )
        shown: list[str] = []
        thoughts: list[str] = []
        result = make_client(stream_response(body)).chat(
            [],
            model="Qwen3.5-4B-NPU",
            tools=[tool],
            on_text=shown.append,
            on_reasoning=thoughts.append,
            options={"enable_thinking": False},
        )
        assert "".join(shown).strip() == "**Python >= 3.13**"
        assert result.content == "**Python >= 3.13**"
        assert bool("".join(thoughts).strip()) is thinking
        assert "think>" not in "".join(shown) + "".join(thoughts)


def test_options_join_the_request_without_replacing_its_own_fields() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, content=sse(delta(content="ok"), "[DONE]"))

    make_client(handler).chat(
        [], model="m", options={"top_p": 0.9, "stop": ["\n"], "stream": False}
    )
    assert (seen["top_p"], seen["stop"], seen["stream"]) == (0.9, ["\n"], True)


def test_on_event_sees_each_chunk_and_can_stop_the_reply() -> None:
    body = sse(delta(content="one"), delta(content="two"), delta(content="three"))
    seen: list[int] = []
    make_client(stream_response(body)).chat(
        [], model="m", on_event=lambda: seen.append(1)
    )
    assert len(seen) == 3

    shown: list[str] = []

    def stop_at_two() -> None:
        if shown:
            raise ConnectionError("the reader left")

    with pytest.raises(ConnectionError):
        make_client(stream_response(body)).chat(
            [], model="m", on_text=shown.append, on_event=stop_at_two
        )
    assert shown == ["one"]


# -- gpt-oss: OpenAI's Harmony format as plain text ---------------------------------


def test_harmony_tool_call_as_gpt_oss_wrote_it() -> None:
    text = (
        "<|channel|>analysis<|message|>We need to inspect config file. Let's list "
        "files.<|end|><|start|>assistant<|channel|>commentary to=functions.glob "
        '<|constrain|>json<|message|>{"path":"", "pattern":"*"}'
    )
    thinking, answer, (call,) = parse_harmony(text)
    assert thinking == "We need to inspect config file. Let's list files."
    assert answer == ""
    assert (call.name, call.arguments) == ("glob", {"path": "", "pattern": "*"})


def test_harmony_tool_call_with_a_slip_runs_with_a_note() -> None:
    text = (
        "<|start|>assistant<|channel|>commentary to=functions.read_file json"
        '<|message|>{"path": "a.py", "limit": 50"}<|call|>'
    )
    _, _, (call,) = parse_harmony(text)
    assert call.arguments == {"path": "a.py", "limit": 50}
    assert call.parse_error is None and 'the " after 50' in call.note
    assert json.loads(call.raw_arguments) == call.arguments


def test_harmony_recipient_before_channel_and_call_end() -> None:
    text = (
        "<|start|>assistant to=functions.read_file<|channel|>commentary json"
        '<|message|>{"path": "a.py"}<|call|>'
    )
    _, _, (call,) = parse_harmony(text)
    assert (call.name, call.arguments) == ("read_file", {"path": "a.py"})


def test_harmony_final_answer() -> None:
    text = (
        "<|channel|>analysis<|message|>The config says 8417.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>The server listens on 8417."
    )
    assert parse_harmony(text) == (
        "The config says 8417.",
        "The server listens on 8417.",
        [],
    )


def test_streamed_harmony_becomes_a_tool_call() -> None:
    body = sse(
        delta(content="<|channel|>analysis<|message|>List files.<|end|>"),
        delta(content="<|start|>assistant<|channel|>commentary to=functions.glob "),
        delta(content='<|constrain|>json<|message|>{"pattern": "*.toml"}<|call|>',
              finish_reason="stop"),
    )  # fmt: skip
    result = make_client(stream_response(body)).chat([], model="gpt-oss-20b-NPU")
    (call,) = result.tool_calls
    assert (call.name, call.arguments) == ("glob", {"pattern": "*.toml"})
    assert (result.content, result.reasoning) == ("", "List files.")


def test_streamed_harmony_shows_only_the_final_answer() -> None:
    body = sse(
        delta(content="<|channel|>analysis<|message|>Think<|end|><|sta"),
        delta(content="rt|>assistant<|channel|>final<|mess"),
        delta(content="age|>The port "),
        delta(content="is 8417.", finish_reason="stop"),
    )
    shown: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="gpt-oss-20b-NPU", on_text=shown.append
    )
    assert "".join(shown) == "The port is 8417."
    assert result.content == "The port is 8417."


def test_unload_posts_to_unload_and_reports_errors() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url.path}")
        return httpx.Response(200, json={"status": "success"})

    make_client(handler).unload()
    assert seen == ["POST /v1/unload"]
    with pytest.raises(ServerError, match="HTTP 500"):
        make_client(lambda r: httpx.Response(500, text="no")).unload()


def test_load_asks_for_a_context_window() -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"status": "success"})

    make_client(handler).load("Qwen3.5-4B-NPU", 20480)
    assert seen == [("/v1/load", {"model_name": "Qwen3.5-4B-NPU", "ctx_size": 20480})]
    with pytest.raises(ServerError, match="HTTP 500: no room"):
        make_client(lambda r: httpx.Response(500, text="no room")).load("m", 1)


def test_loaded_window_reads_health() -> None:
    loaded = [
        {"model_name": "a", "recipe_options": {"ctx_size": 9007}},
        {"model_name": "auto", "recipe_options": {"ctx_size": -1}},
        {"model_name": "kokoro", "recipe_options": {}},
    ]
    client = make_client(
        lambda r: httpx.Response(200, json={"all_models_loaded": loaded})
    )
    assert client.loaded_window("a") == 9007
    assert client.loaded_window("auto") == 0
    assert client.loaded_window("kokoro") == 0
    assert client.loaded_window("not-loaded") == 0
    older = make_client(lambda r: httpx.Response(200, json={"status": "ok"}))
    assert older.loaded_window("a") == 0


def npu_lemonade(
    seen: list[str],
    loaded: list[dict[str, Any]],
    *,
    served: Any = 3000,
    recipe: str = "ryzenai-llm",
) -> httpx.MockTransport:
    """A Lemonade with these models loaded, each of whose entries in /health
    may name its server's address; the NPU server at 127.0.0.1:8001 gives
    served as its max_prompt_length. seen collects the URLs asked for."""

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.host == "127.0.0.1" and request.url.port == 8001:
            if request.url.path != "/health":
                return httpx.Response(404)
            return httpx.Response(
                200, json={"status": "ok", "max_prompt_length": served}
            )
        if request.url.path.endswith("/health"):
            return httpx.Response(200, json={"all_models_loaded": loaded})
        name = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, json={"id": name, "recipe": recipe})

    return httpx.MockTransport(handler)


NPU_ENTRY = {
    "model_name": "Qwen3.5-4B-NPU",
    "recipe": "ryzenai-llm",
    "backend_url": "http://127.0.0.1:8001/v1",
}


def test_prompt_limit_is_what_the_loaded_npu_models_server_says() -> None:
    # ryzenai-server keeps only the last max_prompt_length tokens of a prompt,
    # and Lemonade's /health gives the address of the server to ask (#380).
    seen: list[str] = []
    client = LemonadeClient(
        "http://localhost:13305/api/v1", transport=npu_lemonade(seen, [NPU_ENTRY])
    )
    assert client.prompt_limit("Qwen3.5-4B-NPU") == 3000
    assert seen == [
        "http://localhost:13305/api/v1/health",
        "http://127.0.0.1:8001/health",
    ]
    # Known once, it is not asked again.
    assert client.prompt_limit("Qwen3.5-4B-NPU") == 3000
    assert len(seen) == 2


@pytest.mark.parametrize("served", [None, 0, "4096", "not JSON"])
def test_prompt_limit_is_the_measured_one_where_the_server_gives_none(
    served: Any,
) -> None:
    seen: list[str] = []
    phi = {**NPU_ENTRY, "model_name": "Phi-4-NPU"}
    transport = npu_lemonade(seen, [NPU_ENTRY, phi], served=served)
    if served == "not JSON":
        real = transport

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.port == 8001:
                return httpx.Response(200, text="<html>")
            return real.handle_request(request)

        transport = httpx.MockTransport(handler)
    client = LemonadeClient("http://localhost:13305/api/v1", transport=transport)
    assert client.prompt_limit("Qwen3.5-4B-NPU") == 4096
    # A model not measured gets the server's own default.
    assert client.prompt_limit("Phi-4-NPU") == 2048


def test_prompt_limit_is_not_asked_of_an_npu_server_on_another_computer() -> None:
    # The NPU server listens on 127.0.0.1 of Lemonade's computer: from WSL or
    # another computer it can't be reached, so the measured limit is used.
    seen: list[str] = []
    client = LemonadeClient(
        "http://192.168.1.20:13305/api/v1", transport=npu_lemonade(seen, [NPU_ENTRY])
    )
    assert client.prompt_limit("Qwen3.5-4B-NPU") == 4096
    assert seen == ["http://192.168.1.20:13305/api/v1/health"]


def test_prompt_limit_of_an_npu_server_that_is_not_up_is_the_measured_one() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8001:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"all_models_loaded": [NPU_ENTRY]})

    client = LemonadeClient(
        "http://localhost:13305/api/v1", transport=httpx.MockTransport(handler)
    )
    assert client.prompt_limit("Qwen3.5-4B-NPU") == 4096


@pytest.mark.parametrize("url", ["http://[::1/v1", "not a url", 8001])
def test_prompt_limit_of_an_npu_server_at_an_odd_address_is_the_measured_one(
    url: Any,
) -> None:
    seen: list[str] = []
    entry = {**NPU_ENTRY, "backend_url": url}
    client = LemonadeClient(
        "http://localhost:13305/api/v1", transport=npu_lemonade(seen, [entry])
    )
    assert client.prompt_limit("Qwen3.5-4B-NPU") == 4096


def test_prompt_limit_of_an_npu_model_not_loaded_is_asked_again_once_it_is() -> None:
    seen: list[str] = []
    loaded: list[dict[str, Any]] = []
    client = LemonadeClient(
        "http://localhost:13305/api/v1", transport=npu_lemonade(seen, loaded)
    )
    # By its recipe in /models/{model}, it is an NPU model: the measured
    # limit holds until its own server can say.
    assert client.prompt_limit("Qwen3.5-4B-NPU") == 4096
    assert seen[-1] == "http://localhost:13305/api/v1/models/Qwen3.5-4B-NPU"
    loaded.append(NPU_ENTRY)
    assert client.prompt_limit("Qwen3.5-4B-NPU") == 3000


def test_prompt_limit_is_none_for_other_recipes_and_unknown_answers() -> None:
    seen: list[str] = []
    gguf = {"model_name": "Qwen3.5-4B-GGUF", "recipe": "llamacpp"}
    client = LemonadeClient(
        "http://localhost:13305/api/v1",
        transport=npu_lemonade(seen, [gguf], recipe="llamacpp"),
    )
    assert client.prompt_limit("Qwen3.5-4B-GGUF") is None
    assert client.prompt_limit("Qwen3.5-9B-GGUF") is None  # not loaded
    asked = len(seen)
    assert client.prompt_limit("Qwen3.5-4B-GGUF") is None
    assert len(seen) == asked  # the recipe does not change
    # Lemonade can't say: none, and asked again next time.
    down = make_client(lambda r: httpx.Response(500, text="no"))
    assert down.prompt_limit("Qwen3.5-4B-NPU") is None
    # Ollama's models read all of a prompt that fits.
    assert OllamaClient("http://localhost:11434").prompt_limit("bonsai-2:27b") is None


def test_flatten_tool_history_for_harmony_models() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "type": "function",
                 "function": {"name": "glob", "arguments": '{"pattern": "*"}'}},
                {"id": "b", "type": "function",
                 "function": {"name": "read_file", "arguments": {"path": "x"}}},
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "x"},
        {"role": "tool", "tool_call_id": "b", "content": "hello"},
        {"role": "assistant", "content": "Done."},
    ]  # fmt: skip
    assert flatten_tool_history(messages) == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        # The tool-call message is dropped: the template would render it as a
        # final answer, and gpt-oss would then start the task over.
        {"role": "user", "content": '[You called glob({"pattern": "*"}). Result:]\nx'},
        {
            "role": "user",
            "content": '[You called read_file({"path": "x"}). Result:]\nhello',
        },
        {"role": "assistant", "content": "Done."},
    ]


def test_flatten_keeps_text_said_alongside_a_tool_call() -> None:
    flat = flatten_tool_history(
        [{"role": "assistant", "content": "Checking.", "tool_calls": [
            {"id": "a", "function": {"name": "glob", "arguments": "{}"}}]}]
    )  # fmt: skip
    assert flat == [{"role": "assistant", "content": "Checking."}]


def test_gpt_oss_requests_are_flattened_and_others_are_not() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return stream_response(sse(delta(content="ok", finish_reason="stop")))(request)

    history = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function",
             "function": {"name": "glob", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "x"},
    ]  # fmt: skip
    make_client(handler).chat(history, model="gpt-oss-20b-NPU")
    make_client(handler).chat(history, model="Qwen3-4B-Instruct-2507-NPU")
    assert sent[0]["messages"] == [
        {"role": "user", "content": "[You called glob({}). Result:]\nx"}
    ]
    assert sent[1]["messages"] == history


@pytest.mark.parametrize("model", ["Qwen3.5-9B-GGUF", "Qwen3.5-4B-NPU"])
def test_tool_call_arguments_go_to_lemonade_as_json_objects(model: str) -> None:
    # llama-server reads each call's arguments in the conversation as JSON,
    # and refused the whole request at a write_file call the window had cut
    # off (#312). Arguments that are an object go as they were written, for
    # llama.cpp's prompt cache.
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return stream_response(sse(delta(content="ok", finish_reason="stop")))(request)

    # Qwen3.5-9B-GGUF's call in #175's run, shortened.
    cut = (
        '{"path":"docs/reports.md","content":"stars_per_feed: 14 days\\n'
        "duplicates_per_week: "
    )
    written = [
        cut,
        '{"path": "a.txt" ,"content":"x"}',
        '{"path": "a.txt",}',  # a slip load_json puts right
        "",
        "[]",
    ]
    history: list[dict[str, Any]] = [{"role": "user", "content": "document it"}]
    for n, arguments in enumerate(written):
        history += [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{n}", "type": "function",
                 "function": {"name": "write_file", "arguments": arguments}}]},
            {"role": "tool", "tool_call_id": f"c{n}", "content": "Error: x"},
        ]  # fmt: skip

    make_client(handler).chat(history, model=model)

    def arguments_in(messages: list[dict[str, Any]]) -> list[str]:
        return [
            call["function"]["arguments"]
            for message in messages
            for call in message.get("tool_calls", [])
        ]

    assert arguments_in(sent[0]["messages"]) == [
        "{}",
        '{"path": "a.txt" ,"content":"x"}',
        '{"path": "a.txt"}',
        "{}",
        "{}",
    ]
    # The conversation keeps the calls as they were written.
    assert arguments_in(history) == written


def test_harmony_reply_with_a_stray_role_prefix() -> None:
    body = sse(
        delta(content="assistant<|channel|>analysis<|message|>Check.<|end|>"),
        delta(content="<|start|>assistant<|channel|>final<|message|>8417",
              finish_reason="stop"),
    )  # fmt: skip
    shown: list[str] = []
    result = make_client(stream_response(body)).chat(
        [], model="gpt-oss-20b-NPU", on_text=shown.append
    )
    assert result.content == "8417" and "".join(shown) == "8417"


def read_in_pieces(text: str, size: int, model: str) -> tuple[Completion, str, str]:
    """The reply read from text streamed size characters at a time, with the
    answer and the thinking that were shown."""
    pieces = [text[i : i + size] for i in range(0, len(text), size)]
    body = sse(*(delta(content=p) for p in pieces), delta(finish_reason="stop"))
    shown: list[str] = []
    thought: list[str] = []
    reply = make_client(stream_response(body)).chat(
        [], model=model, on_text=shown.append, on_reasoning=thought.append
    )
    return reply, "".join(shown), "".join(thought)


@pytest.mark.parametrize("size", [1, 5, 1000])
@pytest.mark.parametrize(
    "text",
    [
        "A header comes first, and the body follows `<|message|>`. That is all.",
        "gpt-oss runs a command so:\n\n<|channel|>commentary to=functions.bash "
        + '<|constrain|>json<|message|>{"command": "rm -rf build"}<|call|>\n\nSee?',
        # Begins as a marker does, but is none.
        "<|chat|> is no marker, and <|message|> is one.",
        "<|chan",
        # Begins with a marker, but not with a header.
        "<|channel|> opens a header, and <|message|> ends it.",
        "<|start|>assistant opens a turn, and <|message|> its body.",
        "<|channel|>final is for the answer.",
        # Begins with a header that goes on for too long to be one.
        "<|channel|>final is for the answer. "
        + "".join(f"Line {i} says more. " for i in range(12))
        + "The body follows <|message|> in each.",
    ],
)
def test_harmony_marks_in_another_models_reply_are_text(text: str, size: int) -> None:
    # Only what followed the mark was kept, and the example call was run (#492).
    reply, shown, _ = read_in_pieces(text, size, "Qwen3-4B-Instruct-2507-NPU")
    assert reply.content == shown == text
    assert reply.tool_calls == [] and reply.reasoning == ""


@pytest.mark.parametrize("size", [*range(1, 13), 1000])
def test_gpt_oss_under_another_name_is_known_by_its_first_marker(size: int) -> None:
    # However the marker is cut up: its first piece alone decided what was
    # shown, and "<|chan" showed the whole reply, marks and thinking too (#492).
    thinking = "<|channel|>analysis<|message|>Check.<|end|><|start|>assistant"
    reply, shown, _ = read_in_pieces(
        f"\n{thinking}<|channel|>final<|message|>8417", size, "user.my-model"
    )
    assert reply.content == shown == "8417" and reply.reasoning == "Check."
    reply, shown, _ = read_in_pieces(
        f"{thinking}<|channel|>commentary to=functions.glob <|constrain|>json"
        '<|message|>{"pattern": "*"}<|call|>',
        size,
        "user.my-model",
    )
    (call,) = reply.tool_calls
    assert (call.name, call.arguments) == ("glob", {"pattern": "*"})
    assert reply.content == shown == ""


@pytest.mark.parametrize("size", [1, 7, 1000])
@pytest.mark.parametrize(
    "header",
    [
        "<|channel|>final",
        "<|channel|> final",
        "assistant<|channel|>final",
        "<|start|>assistant<|channel|>final",
        "<|start|> assistant<|channel|> final",
        "<|channel|>commentary to=functions.glob <|constrain|>json",
        " to=functions.glob<|channel|>commentary json",
        "assistant to=functions.glob<|channel|>commentary json",
        "<|start|>assistant to=functions.glob<|channel|>commentary json",
        # The longest name an MCP tool can have.
        f"<|start|>assistant<|channel|>commentary to=functions.{'x' * 64} "
        + "<|constrain|>json",
    ],
)
def test_gpt_oss_under_another_name_can_begin_with_any_header(
    header: str, size: int
) -> None:
    reply, shown, _ = read_in_pieces(f"{header}<|message|>{{}}", size, "user.my-model")
    if "to=" in header:
        (call,) = reply.tool_calls
        assert call.name in ("glob", "x" * 64) and call.arguments == {}
        assert reply.content == shown == ""
    else:
        assert reply.content == shown == "{}" and reply.tool_calls == []


@pytest.mark.parametrize("size", [1, 4, 1000])
def test_a_call_after_a_harmony_header_in_text_is_not_shown(size: int) -> None:
    # Whether the header is one is not known when the reply ends.
    text = "<|channel|>final is what I look for."
    call = (
        '<tool_call>\n{"name": "glob", "arguments": {"pattern": "*.py"}}\n</tool_call>'
    )
    reply, shown, _ = read_in_pieces(f"{text}\n{call}", size, "m")
    assert reply.content == shown.strip() == text
    assert [call.name for call in reply.tool_calls] == ["glob"]


def test_an_answer_that_begins_with_a_harmony_header_is_shown_as_it_comes() -> None:
    text = "<|channel|>final is the channel for the answer, " + "a b c d e f " * 20
    body = sse(
        *(delta(content=word + " ") for word in text.split()),
        {"error": {"message": "stopped"}},
    )
    shown: list[str] = []
    with pytest.raises(ServerError, match="stopped"):
        make_client(stream_response(body)).chat([], model="m", on_text=shown.append)
    assert "".join(shown) == text


def test_a_reply_that_ends_like_a_marker_is_still_thinking() -> None:
    reply, shown, thought = read_in_pieces("<|", 1, "Qwen3.5-4B-NPU")
    assert (reply.content, shown, thought) == ("<|", "", "<|")


def test_a_reply_that_ends_like_a_marker_is_the_answer_after_reasoning() -> None:
    # The server has taken the thinking out of the content already.
    body = sse(
        delta(reasoning_content="Think."),
        delta(content="<", finish_reason="stop"),
    )
    shown: list[str] = []
    thought: list[str] = []
    reply = make_client(stream_response(body)).chat(
        [], model="Qwen3.5-4B-NPU", on_text=shown.append, on_reasoning=thought.append
    )
    assert reply.content == "".join(shown) == "<"
    assert reply.reasoning == "".join(thought) == "Think."


def test_a_loop_after_a_harmony_mark_in_another_models_reply_is_cut() -> None:
    # It was taken for a call to a tool, which may repeat for longer (#492).
    text = "It writes `<|channel|>commentary to=functions.bash <|message|>` first."
    reply, _, _ = read_in_pieces(text + "\nuser\n" * 400, 6, "m")
    assert reply.finish_reason == REPETITION
    reply, _, _ = read_in_pieces(text + "\nuser\n" * 400, 6, "gpt-oss-20b-NPU")
    assert reply.finish_reason == "stop"


# -- Parameters written as attributes, and calls written as Python (#224) ------

# Qwen3.5-4B-NPU's reply in #218's resumed drop8k-run06 and drop8k-run10, as
# streamed after the thinking: each parameter written as an attribute, with
# no closing tags but one.
RUN06_ATTRIBUTES = (
    "<tool_call>\n<function=edit_file>\n"
    '<parameter=file_path="inventory.py"\n'
    '<parameter=old_text="PERISHABLE_RESTOCK_AT = 10"\n'
    '<parameter=new_text="PERISHABLE_RESTOCK_AT = 5"\n'
    "</parameter>\n</function>\n</tool_call>\n\n"
)
# Its next reply in run10: a Python-style call in a <tool_call> never closed.
RUN10_PYTHON = (
    "<tool_call>\nedit_file(\n"
    '    file_path="inventory.py",\n'
    '    old_text="PERISHABLE_RESTOCK_AT = 10",\n'
    '    new_text="PERISHABLE_RESTOCK_AT = 5"\n'
    ")\n\n"
)
RESTOCK = {
    "path": "inventory.py",
    "old_text": "PERISHABLE_RESTOCK_AT = 10",
    "new_text": "PERISHABLE_RESTOCK_AT = 5",
}


def attribute_call(name: str, *parameters: str) -> str:
    body = "\n".join(parameters)
    return f"<tool_call>\n<function={name}>\n{body}\n</function>\n</tool_call>"


def python_call(text: str) -> str:
    return f"<tool_call>\n{text}\n</tool_call>"


def test_parameters_written_as_attributes_are_read() -> None:
    # Read as edit_file {}, the call was refused as one whose value may hold
    # a closing tag, which is not what went wrong (#224).
    (call,) = parse_text_tool_calls(RUN06_ATTRIBUTES, TOOLS)
    assert (call.name, call.arguments, call.parse_error) == ("edit_file", RESTOCK, None)
    assert call.form == ATTRIBUTES
    assert call.note == "(edit_file has no file_path: read as path.)"
    assert json.loads(call.raw_arguments) == RESTOCK
    assert strip_tool_call_text("Editing." + RUN06_ATTRIBUTES) == "Editing."


@pytest.mark.parametrize(
    ("parameters", "arguments"),
    [
        # With > after each value, or </parameter>, or spaces round the =.
        (['<parameter=path="a.py">', '<parameter=old_text="x = 1">'],
         {"path": "a.py", "old_text": "x = 1"}),
        (['<parameter=path="a.py"></parameter>',
          '<parameter=old_text="x = 1">\n</parameter>'],
         {"path": "a.py", "old_text": "x = 1"}),
        (['<parameter=path = "a.py"', '<parameter=old_text= "x = 1"'],
         {"path": "a.py", "old_text": "x = 1"}),
        # Between its quotes, a value is text as written: =, < and >, a
        # closing tag, new lines (kept at its ends too), or nothing.
        (['<parameter=path="a.py"', '<parameter=old_text="if a < b > c: x = 1"',
          '<parameter=new_text="ends </parameter> and </function> here"'],
         {"path": "a.py", "old_text": "if a < b > c: x = 1",
          "new_text": "ends </parameter> and </function> here"}),
        (['<parameter=path="a.py"', '<parameter=old_text="\nx = 1\ny = 2\n"',
          '<parameter=new_text=""'],
         {"path": "a.py", "old_text": "\nx = 1\ny = 2\n", "new_text": ""}),
        # Of another type than text, read as an XML-style value is.
        (['<parameter=path="a.py"', '<parameter=replace_all="true"'],
         {"path": "a.py", "replace_all": True}),
    ],
)  # fmt: skip
def test_attribute_values_are_read_as_written(
    parameters: list[str], arguments: dict[str, Any]
) -> None:
    (call,) = parse_text_tool_calls(attribute_call("edit_file", *parameters), TOOLS)
    assert (call.arguments, call.parse_error, call.form) == (
        arguments,
        None,
        ATTRIBUTES,
    )
    text = attribute_call("read_file", '<parameter=path="7"', '<parameter=offset="20"')
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {"path": "7", "offset": 20}


@pytest.mark.parametrize(
    ("parameters", "reason"),
    [
        # An escape could be meant as written or as an escape.
        (['<parameter=path="a.py"', r'<parameter=new_text="say \"hi\""'],
         ATTRIBUTE_ESCAPED),
        (['<parameter=path="a.py"', r'<parameter=new_text="x = 1\ny = 2"'],
         ATTRIBUTE_ESCAPED),
        ([r'<parameter=path="C:\work\notes.txt"'], ATTRIBUTE_ESCAPED),
        # A quote mark in a value ends it early, and the rest is left over.
        (['<parameter=path="a.py"', '<parameter=new_text="say "hi" now"'],
         ATTRIBUTE_LEFT_OVER),
        (['<parameter=path="a.py"', '<parameter=old_text="x"', "I will edit it."],
         ATTRIBUTE_LEFT_OVER),
        (['<parameter=path="a.py">a.py</parameter>'], ATTRIBUTE_LEFT_OVER),
        (['<parameter=path="a.py"', '<parameter=path="b.py"'], ATTRIBUTE_TWICE),
    ],
)  # fmt: skip
def test_attribute_values_that_can_be_read_two_ways_are_not_read(
    parameters: list[str], reason: str
) -> None:
    (call,) = parse_text_tool_calls(attribute_call("edit_file", *parameters), TOOLS)
    assert call.arguments == {}
    assert call.parse_error == ATTRIBUTES_UNREAD.format(reason=reason)
    assert call.form == ATTRIBUTES


def test_other_text_like_attributes_is_unclear_as_before() -> None:
    # Single quotes, which text holds as apostrophes.
    parameters = ["<parameter=path='a.py'", "<parameter=old_text='x = 1'"]
    (call,) = parse_text_tool_calls(attribute_call("edit_file", *parameters), TOOLS)
    assert (call.arguments, call.form) == ({}, "")
    assert (call.parse_error or "").startswith(UNCLEAR_XML)


@pytest.mark.parametrize(
    "parameters",
    [
        # As Qwen3.5 wrote it after its attribute call was refused on main.
        ['<parameter=file_path="inventory.py"',
         "<parameter=old_text>\nPERISHABLE_RESTOCK_AT = 10\n</parameter>",
         "<parameter=new_text>\nPERISHABLE_RESTOCK_AT = 5\n</parameter>"],
        # A value holding <parameter=name>.
        ['<parameter=path="a.py"', '<parameter=new_text="<parameter=x>"'],
    ],
)  # fmt: skip
def test_attributes_mixed_with_named_parameters_are_named(
    parameters: list[str],
) -> None:
    # Read as an XML-style call, as before, which they cannot be; the error
    # said a value may hold </parameter>, which is not what went wrong.
    (call,) = parse_text_tool_calls(attribute_call("edit_file", *parameters), TOOLS)
    assert (call.arguments, call.form) == ({}, ATTRIBUTES)
    assert call.parse_error == ATTRIBUTES_UNREAD.format(reason=ATTRIBUTES_MIXED)


def test_an_attribute_the_tool_lacks_is_named() -> None:
    text = attribute_call(
        "edit_file", '<parameter=path="a.py"', '<parameter=changes="x = 2"'
    )
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {}
    assert call.parse_error == (
        "a parameter has a name edit_file does not have (changes): its "
        "parameters are new_text, old_text, path, replace_all"
    )


def test_attribute_text_in_a_value_of_a_well_formed_call_stays_text() -> None:
    # Hearth's own tests hold such text.
    content = "TEXT = '<parameter=file_path=\"inventory.py\"'"
    (call,) = parse_text_tool_calls(
        xml_call("write_file", path="t.py", content=content), TOOLS
    )
    assert call.arguments == {"path": "t.py", "content": content}
    assert (call.parse_error, call.form) == (None, "")


def test_an_attribute_call_cut_off_by_the_token_limit_is_cut_off() -> None:
    # In a value: its closing quote never came.
    text = (
        '<tool_call>\n<function=write_file>\n<parameter=path="big.py"\n'
        '<parameter=content="def a():\n    return 1\n\n\ndef b():\n    retu'
    )
    (call,) = parse_text_tool_calls(text, TOOLS, cut_short=True)
    assert call.cut_off and call.parse_error == CUT_OFF
    # After a whole value, more parameters may have been to come.
    text = '<tool_call>\n<function=write_file>\n<parameter=path="big.py"\n'
    (call,) = parse_text_tool_calls(text, TOOLS, cut_short=True)
    assert call.cut_off
    # Nor is a stream that simply ended there read: see the next test.
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert (call.arguments, call.cut_off) == ({}, False)
    assert call.parse_error == ATTRIBUTES_UNREAD.format(reason=ATTRIBUTES_UNENDED)


def test_an_attribute_call_without_its_end_is_not_read() -> None:
    # The value holds "</tool_call>: read as the end of the block, it left a
    # write_file of print(. Read to the block's own end, the quotes in the
    # value leave text over.
    text = attribute_call(
        "write_file",
        '<parameter=path="tags.py"',
        '<parameter=content="print("</tool_call>")"',
    )
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert (call.name, call.arguments, call.form) == ("write_file", {}, ATTRIBUTES)
    assert call.parse_error == ATTRIBUTES_UNREAD.format(reason=ATTRIBUTE_LEFT_OVER)


def test_unread_attribute_text_is_not_read_by_bare_names() -> None:
    # A value with a quote mark in it is left over, and the <path> in it
    # would have been read as the call's path, as #140's bare names are.
    text = attribute_call(
        "edit_file",
        '<parameter=path="a.py"',
        '<parameter=new_text="use <path>b.py</path> "here""',
    )
    (call,) = parse_text_tool_calls(text, TOOLS)
    assert call.arguments == {}
    assert call.parse_error == ATTRIBUTES_UNREAD.format(reason=ATTRIBUTE_LEFT_OVER)


def test_a_number_too_long_to_read_stays_text() -> None:
    # json.loads raised ValueError, not JSONDecodeError, and Hearth crashed.
    digits = "1" * 5000
    for text in (
        attribute_call("read_file", '<parameter=path="a.py"', f'<parameter=offset="{digits}"'),
        xml_call("read_file", path="a.py", offset=digits),
    ):  # fmt: skip
        (call,) = parse_text_tool_calls(text, TOOLS)
        assert call.arguments == {"path": "a.py", "offset": digits}


def test_a_call_written_as_python_is_read() -> None:
    # Hearth read no call from it and hid it, so the reply looked empty, and
    # the model was told "Your reply was empty" (#224).
    (call,) = parse_text_tool_calls(RUN10_PYTHON, TOOLS)
    assert (call.name, call.arguments, call.parse_error) == ("edit_file", RESTOCK, None)
    assert call.form == PYTHON
    assert call.note == "(edit_file has no file_path: read as path.)"
    assert json.loads(call.raw_arguments) == RESTOCK
    (closed,) = parse_text_tool_calls(RUN10_PYTHON + "</tool_call>", TOOLS)
    assert closed.arguments == RESTOCK
    assert strip_tool_call_text("Editing." + RUN10_PYTHON) == "Editing."


@pytest.mark.parametrize(
    ("text", "name", "arguments"),
    [
        ("read_file(path='a.py', offset=20)", "read_file",
         {"path": "a.py", "offset": 20}),
        # New lines in a triple-quoted value are as written.
        ('write_file(path="a.py", content="""x = 1\nprint("y")\n""")',
         "write_file", {"path": "a.py", "content": 'x = 1\nprint("y")\n'}),
        ('edit_file(path="a.py", old_text="a", new_text="b", replace_all=True)',
         "edit_file",
         {"path": "a.py", "old_text": "a", "new_text": "b", "replace_all": True}),
        ('todo_write(todos=[{"content": "read it", "status": "pending"}])',
         "todo_write", {"todos": [{"content": "read it", "status": "pending"}]}),
        ('read_file(\n    path="a.py",  # the file\n    offset=None,\n)',
         "read_file", {"path": "a.py", "offset": None}),
        # A name that is a key in a JSON value, read as broken JSON's name.
        ("""write_file(path="a.json", content='{"name": "demo"}')""",
         "write_file", {"path": "a.json", "content": '{"name": "demo"}'}),
        # A line range, which read_file's adapt reads as offset and limit.
        ('read_file(path="a.py", line_start=3, line_end=9)', "read_file",
         {"path": "a.py", "line_start": 3, "line_end": 9}),
    ],
)  # fmt: skip
def test_python_values_are_read_as_written(
    text: str, name: str, arguments: dict[str, Any]
) -> None:
    (call,) = parse_text_tool_calls(python_call(text), TOOLS)
    assert (call.name, call.arguments, call.parse_error) == (name, arguments, None)


@pytest.mark.parametrize(
    "text",
    [
        # Not a tool's name.
        'print(path="a.py")',
        'delete_file(path="a.py")',
        'os.remove(path="a.py")',
        'tools.read_file(path="a.py")',
        # More than one call, or more than a call.
        'read_file(path="a.py")\nThat reads it.',
        'read_file(path="a.py")\nread_file(path="b.py")',
        'x = read_file(path="a.py")',
        'read_file(path="a.py").strip()',
        'read_file(path="a.py") or read_file(path="b.py")',
        "[read_file(path=p) for p in paths]",
        'read_file(path="a.py"',
        "read_file",
    ],
)
def test_text_that_is_not_one_call_of_a_tool_is_not_read(text: str) -> None:
    assert parse_text_tool_calls(python_call(text), TOOLS) == []


def test_a_python_call_is_read_only_by_the_tools_given() -> None:
    assert parse_text_tool_calls(RUN10_PYTHON) == []


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ('edit_file("a.py", "x = 1", "x = 2")',
         "an argument is given without its name"),
        ("edit_file(**changes)", "an argument is given without its name"),
        ("read_file(path=name)",
         ("the value of path is not a string, number, True, False, None, or a "
          "list or dict of those")),
        ('read_file(path=str("a.py"))', "the value of path is not a string"),
        ('write_file(path="a.py", content=f"{x}")',
         "the value of content is not a string"),
        ('write_file(path="a.py", content=b"x")', "the value of content is not"),
        ('todo_write(todos={"a"})', "the value of todos is not"),
        ('todo_write(todos=("a",))', "the value of todos is not"),
        # A backslash: as written, or an escape?
        ('edit_file(path="a.py", old_text="x", new_text="a\\nb")',
         ("the value of new_text holds a backslash, which can be read more "
          "than one way")),
        ('edit_file(path="a.py", old_text="x", new_text="say \\"hi\\"")',
         "the value of new_text holds a backslash"),
        ('read_file(path="C:\\work\\a.py")', "the value of path holds a backslash"),
        ('read_file(path=r"C:\\work\\a.py")', "the value of path holds a backslash"),
        ('todo_write(todos=["a\\tb"])', "the value of todos holds a backslash"),
        # Quote marks in a value that end it early, where the rest parses.
        ('edit_file(path="a.py", old_text="x = """, new_text="y")',
         ("two strings run together in it, which is how one value with quote "
          "marks in it is read")),
        ('write_file(path="a.py", content="""x = """"""\n""")',
         "two strings run together"),
        # Or that leave the rest of the value read as another argument.
        ('write_file(path="a.py", content="x", mode="w")',
         ("a parameter has a name write_file does not have (mode): its "
          "parameters are content, path")),
        ('write_file(path="a.py", content="see", path="b.py")',
         "a parameter is given twice"),
        # Python reads a carriage return in a string as a new line.
        ('write_file(path="a.py", content="""x = 1\r\ny = 2\r\n""")',
         "the value of content holds a carriage return, which is not kept"),
        ("read_file(path='a.py', offset=0x" + "f" * 4000 + ")",
         "the value of offset is too long a number"),
    ],
)  # fmt: skip
def test_a_python_call_with_an_argument_that_is_not_plain_is_sent_back(
    text: str, problem: str
) -> None:
    (call,) = parse_text_tool_calls(python_call(text), TOOLS)
    name = text.split("(")[0]
    assert (call.name, call.arguments, call.form) == (name, {}, PYTHON)
    assert call.parse_error is not None
    assert call.parse_error.startswith(
        f"it was written as a Python call, {name}(...), and {problem}"
    )


def test_a_python_call_cut_off_by_the_token_limit_is_not_read() -> None:
    text = '<tool_call>\nwrite_file(path="big.py", content="""def a():\n    retu'
    assert parse_text_tool_calls(text, TOOLS, cut_short=True) == []
    result = chat_reply(delta(content=text), delta(finish_reason="length"))
    assert (result.tool_calls, result.content) == ([], "")


def test_a_streamed_python_call_becomes_a_tool_call() -> None:
    text = "I'll make the edit.\n</think>\n\n" + RUN10_PYTHON
    chunks = [text[i : i + 7] for i in range(0, len(text), 7)]
    shown: list[str] = []
    result = make_client(
        stream_response(sse(*(delta(content=c) for c in chunks), "[DONE]"))
    ).chat([], model="Qwen3.5-4B-NPU", tools=TOOLS, on_text=shown.append)
    (call,) = result.tool_calls
    assert (call.name, call.arguments) == ("edit_file", RESTOCK)
    assert result.content == "" and "".join(shown).strip() == ""
    assert result.unread_call == ""


# Qwen3.5-4B-NPU's reply in one of #218's injected histories: neither JSON nor
# <function=name>, so no call is read from it.
UNREADABLE = (
    "</think>\n\n<tool_call>\n<tool_calls>\n<tool_name>edit_file</tool_name>\n"
    "<parameter=file_path>inventory.py</parameter>\n"
    "<parameter=old_text>PERISHABLE_RESTOCK_AT = 10</parameter>\n"
    "<parameter=new_text>PERISHABLE_RESTOCK_AT = 5</parameter>\n</parameter>\n"
    "</function>\n</tool_call>\n\n"
)


def test_a_reply_of_only_an_unread_call_keeps_its_text() -> None:
    result = chat_reply(delta(content=UNREADABLE), delta(finish_reason="stop"))
    assert (result.tool_calls, result.content) == ([], "")
    assert result.unread_call.startswith("<tool_calls>\n<tool_name>edit_file")
    # Not when a call was read, nor when there was no <tool_call>.
    read = chat_reply(delta(content=RUN06_ATTRIBUTES), delta(finish_reason="stop"))
    assert read.tool_calls and read.unread_call == ""
    plain = chat_reply(delta(content="All done."), delta(finish_reason="stop"))
    assert plain.unread_call == ""
    empty = chat_reply(delta(content="<tool_call>\n</tool_call>"), delta())
    assert empty.unread_call == ""


# A file's name that is not UTF-8, half an emoji, one whose halves are apart, and
# text that UTF-8 has bytes for (#395).
ODD_TEXT = (
    "caf\udce9.txt \ud83d! \ud83d\ude00 | é 日本 😀 👩\u200d👧 \x00 \ufeff \u2028"
)
SENT_TEXT = "caf\ufffd.txt \ufffd! 😀 | é 日本 😀 👩\u200d👧 \x00 \ufeff \u2028"


def test_only_what_utf8_has_no_bytes_for_is_replaced() -> None:
    every = "".join(map(chr, [*range(0xD800), *range(0xE000, 0x110000)]))
    assert encode_text(every) == every.encode("utf-8")
    assert encode_text(every + "\ud83d") == (every + "\ufffd").encode("utf-8")
    assert encode_text(ODD_TEXT) == SENT_TEXT.encode("utf-8")
    for half in map(chr, range(0xD800, 0xE000)):
        assert encode_text(f"a{half}b{half}") == "a\ufffdb\ufffd".encode()


@pytest.mark.parametrize("client_class", [LemonadeClient, OllamaClient])
def test_a_character_utf8_has_no_bytes_for_does_not_fail_a_request(
    client_class: type[ChatClient],
) -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"status": "success", "done": True})

    client = client_class("http://model.test", transport=httpx.MockTransport(handler))
    client.load(ODD_TEXT, 8192)
    tools = [{"type": "function", "function": {"name": "t", "description": ODD_TEXT}}]
    messages = [{"role": "user", "content": ODD_TEXT}]
    client.chat(messages, model="m", tools=tools)
    load, chat = (json.loads(request.content.decode("utf-8")) for request in sent)
    assert SENT_TEXT in load.values()
    assert chat["messages"] == [{"role": "user", "content": SENT_TEXT}]
    assert chat["tools"][0]["function"]["description"] == SENT_TEXT
    assert messages[0]["content"] == ODD_TEXT  # the name still opens the file


@pytest.mark.parametrize("client_class", [LemonadeClient, OllamaClient])
def test_any_other_request_is_sent_as_httpx_sends_json(
    client_class: type[ChatClient],
) -> None:
    # A server reuses its work on a prompt that starts with the same bytes, so
    # they stay what they were: compact, and with é as itself.
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"status": "success", "done": True})

    client = client_class("http://model.test", transport=httpx.MockTransport(handler))
    client.load("mödel", 8192)
    client.chat(
        [{"role": "user", "content": f'"{SENT_TEXT}"\\ \t\r\n\x7f / <a>'}],
        model="mödel",
        temperature=0.1,
        options={"top_p": 1e-9, "stop": [], "seed": None},
    )
    client.list_models()
    with pytest.raises(ValueError):  # not JSON, so not sent
        client.chat([], model="m", temperature=float("nan"))
    assert [request.method for request in sent] == ["POST", "POST", "GET"]
    with httpx.Client() as plain:
        for request in sent[:2]:
            body = json.loads(request.content)
            same = plain.build_request("POST", request.url, json=body)
            assert request.content == same.content
            assert dict(request.headers) == dict(same.headers)
    assert sent[2].content == b"" and "content-type" not in sent[2].headers


def test_a_models_name_can_hold_what_utf8_has_no_bytes_for(tmp_path) -> None:
    # Typed after /model, such a name ended the session. With a debug log, so
    # did the note in it about the server's answer (#395).
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        return httpx.Response(404, text=json.dumps({"error": "no \ud83d"}))

    client = LemonadeClient(
        "http://localhost:13305/v1",
        transport=httpx.MockTransport(handler),
        debug_log=tmp_path / "debug.log",
    )
    client.template_dir = tmp_path
    assert client.loaded_as_hearth_loads("caf\udce9")
    assert asked == ["/v1/models/caf\ufffd"]
    log = (tmp_path / "debug.log").read_text(encoding="utf-8")
    assert "no copy of caf\\udce9's chat template yet" in log and "no \\ud83d" in log
