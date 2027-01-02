"""Clients for the model servers Hearth runs on: Lemonade and Ollama.

``LemonadeClient`` speaks Lemonade Server's OpenAI-compatible Chat Completions
API, and ``OllamaClient`` Ollama's own chat API (see its docstring). Both turn
a reply into the same OpenAI-style chunks, read by ``_collect_stream``.

Lemonade's NPU backend (`ryzenai-llm`) has a few streaming habits this module
smooths over:

* It streams the model's raw ``<tool_call>{...}</tool_call>`` text as ordinary
  content, then sends the parsed ``tool_calls`` delta at the very end.
* That final delta arrives *after* a chunk with ``finish_reason: "stop"``, so
  the stream must be read until ``[DONE]``.
* Every call gets the id ``"-"``, so ids are reassigned to be unique.
* Some models only ever write the text form; it is parsed as a fallback.
  Most write JSON inside ``<tool_call>``; Qwen3.5 writes XML-style
  ``<function=name><parameter=key>value</parameter></function>``, where a
  value is text unless the tool declares another type for it. It sometimes
  opens a parameter with its bare name (``<path>``), which the server's
  parser drops; a call with no ``<parameter=`` reads those instead. It has
  also written each parameter as an attribute (``<parameter=path="a.py"``),
  and a whole call as Python (``edit_file(path="a.py", ...)``); both are
  read when nothing in them can be read two ways (#224).
* A reply that runs out of tokens in the middle of a call still reads as a
  call, with whatever arguments it got to. Such a call is marked ``cut_off``
  and not run. The backend ends such a reply with ``"stop"``, not
  ``"length"``, and sends no structured call after the cut-off text; a
  ``usage.completion_tokens`` equal to ``max_tokens`` is what shows the cut,
  and the reply's ``finish_reason`` is then made ``"length"``.
* Lemonade's llama.cpp backend (GGUF models) sends no ``usage`` in a stream
  unless asked. Its last chunk has llama-server's own ``timings`` instead, and
  the counts are taken from those (#261): ``cache_n`` + ``prompt_n`` prompt
  tokens, of which ``cache_n`` were kept from the request before, and
  ``predicted_n`` written. It reads the arguments of every call in the
  history as JSON and refuses the request at any it cannot read, such as a
  cut-off call's, so those go as an object (``lemonade_messages``, #312).
  Two things there made each new user message, a follow-up or a nudge, read
  the turn again (#349). Qwen3.5's template drops the empty thinking block
  from earlier replies, so the model is loaded with Hearth's copy of it
  (``chat_templates``). And Lemonade's ``enable_thinking: false`` changes the
  request around the last user message, so with that copy thinking goes off
  by the chat template's own ``chat_template_kwargs``; the NPU models ignore
  that and keep ``enable_thinking``, as do GGUF models without the copy.
* Reasoning models such as Qwen3.5 stream their thinking as ordinary content
  ending in ``</think>``; that part is moved to ``reasoning``, and goes to
  ``on_reasoning`` as it streams (see ``ThinkingFilter``). Thinking that never
  reaches ``</think>`` is the whole reply: it streams as thinking, and is the
  ``content`` of the result.
* gpt-oss writes OpenAI's Harmony format as plain text: ``<|channel|>analysis``
  for thinking, ``<|channel|>commentary to=functions.NAME ... <|message|>{json}``
  for a tool call and ``<|channel|>final`` for the answer. A reply of a model
  with another name, or of any model on Ollama, which takes the markers out
  itself, is read so only when it begins with such a header: further on, as in
  an answer about the format, the markers are text (#492). The NPU server also
  drops ``tool_calls`` from earlier assistant messages, which
  gpt-oss's chat template then rejects, so its history is sent flattened (see
  ``flatten_tool_history``).
* The chunk carrying ``finish_reason`` repeats the last token (``5..`` for
  ``5.``), which streaming-off output does not. ``repair_final_chunk`` drops
  the repeat.
"""

from __future__ import annotations

import ast
import io
import itertools
import json
import math
import re
import time
import tokenize
import uuid
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

import httpx

from . import chat_templates
from .config import encode_text
from .images import short_data

TextCallback = Callable[[str], None]
EventCallback = Callable[[], None]

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
# What opens a call, and not only names the tag, as prose about it does. Inside
# a value, it is an example of one.
_CALL_START = re.compile(r"<tool_call>\s*(?:<function=|\{|[A-Za-z_]\w*\s*\()")
# The end of an XML-style call. Outside every block, it is what is left of a
# call whose block was read as ending too soon (#490).
_CALL_TAIL = re.compile(r"</parameter>\s*</function>|</function>\s*</tool_call>")
# Qwen3.5 does not escape </function> or </parameter> inside a value, so each
# closes only where the format lets it: </function> before the next call (in
# this block, or in a new one when </tool_call> was left out) or the end of
# the block, </parameter> before the next parameter or the end of the call
# (#103).
_XML_FUNCTION = re.compile(
    r"<function=([^>\s]+)>(.*?)"
    r"(?:</function>(?=\s*(?:<function=|<tool_call>\s*<function=|\Z))|\Z)",
    re.DOTALL,
)
_XML_PARAMETER_OPEN = re.compile(r"<parameter=([^>\s]+)>")
_XML_VALUE_CLOSED = re.compile(r"(.*?)</parameter>(?=\s*(?:<parameter=|\Z))", re.DOTALL)
# Without its closing tag, a value ends where the next parameter opens.
_XML_VALUE_OPEN = re.compile(r"(.*?)(?=<parameter=|\Z)", re.DOTALL)
# A parameter written as an attribute, as Qwen3.5 wrote edit_file's (#224):
# <parameter=file_path="inventory.py", then perhaps > and </parameter>. The
# value is read only when it is in double quotes with no quote mark or
# backslash inside: then there is one way to read it.
_XML_ATTRIBUTE = re.compile(
    r'<parameter=([A-Za-z_]\w*)[ \t]*=[ \t]*"([^"\\]*)"[ \t]*>?\s*(?:</parameter>\s*)?'
)
# The same, with backslash escapes in the value: only to say why it was not
# read.
_XML_ATTRIBUTE_ESCAPED = re.compile(
    r'<parameter=([A-Za-z_]\w*)[ \t]*=[ \t]*"((?:[^"\\]|\\.)*)"[ \t]*>?\s*'
    r"(?:</parameter>\s*)?",
    re.DOTALL,
)
_XML_ATTRIBUTE_OPEN = re.compile(r'<parameter=[A-Za-z_]\w*[ \t]*=[ \t]*"')
_XML_NAMED_OPEN = re.compile(r"<parameter=[A-Za-z_]\w*>")
# A Python-style call, as Qwen3.5 wrote one in a <tool_call> (#224):
# edit_file(file_path="inventory.py", old_text="...", new_text="...").
_PYTHON_CALL = re.compile(r"[A-Za-z_]\w*\s*\(")
# ToolCall.form for the calls read from those two (#224).
ATTRIBUTES = "attributes"
PYTHON = "python"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
HARMONY_MESSAGE = "<|message|>"
# What a reply in Harmony begins with: a channel, or the tool it calls. The role
# before it is often left out, as gpt-oss's chat template has written it. A
# marker alone can begin an answer about the format.
HARMONY_STARTS = tuple(
    (role + start).lstrip()
    for role in ("", "assistant", "<|start|>assistant")
    for start in (
        "<|channel|>analysis",
        "<|channel|>commentary",
        "<|channel|>final",
        " to=",
    )
)
# The most characters its first header takes. A call of a tool with a name of 64
# characters, the longest allowed, takes about 150.
HARMONY_HEADER = 200
# One Harmony message: a header (channel, recipient), then its body, which ends
# at <|end|>, <|call|>, <|return|>, the next message or the end of the text.
_HARMONY = re.compile(
    r"((?:<\|start\|>[^<]*)?(?:<\|channel\|>|to=)[^<]*"
    r"(?:<\|(?:channel|constrain)\|>[^<]*)*)"
    r"<\|message\|>(.*?)(?=<\|end\|>|<\|call\|>|<\|return\|>|<\|start\|>|<\|channel\|>|$)",
    re.DOTALL,
)
_HARMONY_CHANNEL = re.compile(r"<\|channel\|>\s*(\w+)")
_HARMONY_RECIPIENT = re.compile(r"\bto=(?:functions\.)?([\w.-]+)")


class ServerError(RuntimeError):
    """The model server could not be reached or answered with an error."""

    # The HTTP status of the answer, when there was one.
    status: int | None = None


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    parse_error: str | None = None
    # The reply ran out of tokens before this call was complete: its
    # arguments are only the part that was written. parse_error says so.
    cut_off: bool = False
    # For the model, when its arguments were read only after a repair (#115).
    note: str = ""
    # How the call was written, when Hearth read it from a form other than
    # JSON or <parameter=name>value</parameter> pairs: ATTRIBUTES or PYTHON
    # (#224). Empty otherwise.
    form: str = ""

    def to_message(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.raw_arguments or json.dumps(self.arguments),
            },
        }


@dataclass(frozen=True)
class Timing:
    """Where a streamed reply's time went, as the client saw it.

    Lemonade reads the whole prompt before it writes the first token, so the
    wait for that token is the time spent reading the prompt; the rest of the
    stream is decoding. Timing the stream here costs nothing, where asking
    Lemonade's /stats after each reply would cost a request per step.
    """

    first_token: float  # seconds from sending the request to the first token
    decoding: float  # seconds from the first token to the end of the stream


@dataclass
class Completion:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str = ""
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    # None when the reply had no generated text to time.
    timing: Timing | None = None
    # The text of a <tool_call> block the reply held when no call could be
    # read from the reply (#224). content no longer shows it, so a reply of
    # only such a block looks empty, and is not.
    unread_call: str = ""
    # Ollama ended the reply with an error that names no call, so nothing of
    # it is here (see aborted_reply). finish_reason says how it is answered.
    aborted: bool = False


def new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"


def parse_arguments(
    raw: object, repair: bool = True
) -> tuple[dict[str, Any], str | None, str]:
    """Decode a tool call's arguments; returns (arguments, error, note).

    A tool call written as text can hold any JSON value, such as a list.
    JSON that :func:`load_json` reads only after a repair comes with a note
    for the model, as ``Tool.coerce`` gives one; otherwise the note is empty.
    repair=False reads the JSON as it is, for arguments that may be cut off.
    """
    if raw is None or raw == "":
        return {}, None, ""
    if isinstance(raw, dict):
        return raw, None, ""
    if not isinstance(raw, str):
        return {}, "arguments must be a JSON object", ""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        value, note = load_json(text) if repair else (json.loads(text), "")
    except json.JSONDecodeError as exc:
        return {}, f"arguments are not valid JSON ({exc.msg})", ""
    if not isinstance(value, dict):
        return {}, "arguments must be a JSON object", ""
    return value, None, note


# A number, true, false or null that is a value: after a colon, a comma or [.
_LITERAL_BEFORE = re.compile(
    r"[:,\[]\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)$"
)

# The next character that is not white space; empty at the end of the text.
_NEXT_CHAR = re.compile(r"\s*(\S?)")


def load_json(text: str) -> tuple[Any, str]:
    """``json.loads``, putting right two slips that have only one reading.

    Models write a trailing comma (``{"path": "notes.txt",}``) or a stray
    quote straight after a number (``"limit": 50"}``), and asking again costs
    a whole step (#115). Outside string values, a comma before ``}`` or
    ``]`` and a ``"`` straight after a number, true, false or null and before
    ``,``, ``}`` or ``]`` are dropped. Nothing inside a string is touched:
    a guess there could change what write_file or bash is given.

    Returns the value and a note for the model, empty when the text was
    valid as it was. Raises the first ``JSONDecodeError`` when the repaired
    text does not parse either. Repairs only drop characters, so text that
    stops in the middle (a call cut off at the token limit) cannot become
    whole.
    """
    try:
        return json.loads(text), ""
    except json.JSONDecodeError as first:
        repaired, dropped = _drop_slips(text)
        if not dropped:
            raise
        try:
            value = json.loads(repaired)
        except json.JSONDecodeError:
            raise first from None
    fixes = " and ".join(dict.fromkeys(dropped))
    return value, f"(The arguments were not valid JSON; read them without {fixes}.)"


def _drop_slips(text: str) -> tuple[str, list[str]]:
    """The text without the slips :func:`load_json` puts right, and what they were."""
    out: list[str] = []
    dropped: list[str] = []
    in_string = escaped = False
    for i, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            out.append(char)
            continue
        if char in ',"':
            after = _NEXT_CHAR.match(text, i + 1).group(1)  # type: ignore[union-attr]
            if char == "," and after in ("}", "]"):
                dropped.append(f"the comma before {after}")
                continue
            if char == '"' and after in (",", "}", "]"):
                if literal := _LITERAL_BEFORE.search("".join(out[-40:])):
                    dropped.append(f'the " after {literal.group(1)}')
                    continue
        if char == '"':
            in_string = True
        out.append(char)
    return "".join(out), dropped


# The parse_error of a call that the reply's token limit cut short.
CUT_OFF = (
    "the reply reached its length limit before this call was complete, so it "
    "was not run"
)
# The parse_error of a call cut short where the reply got stuck in a loop.
LOOPED_CALL = (
    "the reply got stuck repeating itself inside this call and was cut off, "
    "so it was not run"
)


def parse_text_tool_calls(
    content: str,
    tools: Sequence[dict[str, Any]] | None = None,
    cut_short: bool = False,
) -> list[ToolCall]:
    """Find tool calls the model wrote as text inside ``<tool_call>`` tags.

    The body is JSON (``{"name": ..., "arguments": {...}}``) for most models,
    or XML-style ``<function=name><parameter=key>value</parameter></function>``.
    A body that is one Python-style call of one of the tools is read too
    (see :func:`_parse_python_call`). tools are the schemas the model was
    given, which say what type each XML-style value has.

    cut_short says that the reply ran out of tokens. A call it stopped in
    the middle of is then marked ``cut_off``. JSON that stops in the middle
    does not parse, which shows, but an XML-style call without its closing
    tags reads as a whole call (a stream may simply end before them): a
    write_file cut off at the limit wrote the first part of the file over
    all of it and reported success (#84).

    A value can hold ``</tool_call>`` too, or a whole call, as a file about
    tool calls does. Where that leaves open what the call is, none of the
    reply's calls that it puts in doubt is run: cut at the first
    ``</tool_call>``, a write_file wrote part of its file, and the next
    example in that file ran as a call of its own (#490).
    """
    calls: list[ToolCall] = []
    in_doubt = left_over = after_xml = False
    blocks = _blocks(content)
    for block, following in itertools.zip_longest(blocks, blocks[1:]):
        body = block.body.strip()
        if not body:
            continue
        after = content[block.end : following.start if following else None]
        # The NPU backend sometimes repeats the closing tag.
        after = after.strip().removeprefix(TOOL_CALL_CLOSE).strip()
        # Only a block without its closing tag can be where the reply stopped.
        open_ended = cut_short and not block.closed
        before = len(calls)
        if body.startswith("<function="):
            after_xml = True
            # Or one whose </tool_call> may be text in the value it is in:
            # then the call is not whole, and more of it follows.
            unsure = bool(after) or following is not None
            unsure = unsure or (cut_short and not _ends_block(block.body))
            found = _parse_xml_calls(body, tools, open_ended or unsure)
            # Of a call that holds another, the rest is text in its value.
            calls.extend(found[:1] if block.holds_a_call else found)
            in_doubt = in_doubt or (unsure and any(c.cut_off for c in found))
        # Before broken JSON, whose name is looked for anywhere in the text:
        # in a Python call, that is in a value, such as a JSON file's content.
        elif python := _parse_python_call(body, tools):
            calls.append(python)
        elif call := _parse_json_call(body, repair=not open_ended):
            if open_ended and call.parse_error:
                _mark_cut_off(call)
            calls.append(call)
        in_doubt = in_doubt or block.holds_a_call
        # From the first call in doubt on, what looks like a call may be text.
        if in_doubt:
            for call in calls[before:]:
                if cut_short:
                    _mark_cut_off(call)
                elif call.parse_error is None or call.cut_off:
                    _mark_unclear(call, UNCLEAR_END)
        left_over = left_over or (after_xml and bool(_CALL_TAIL.search(after)))
    if left_over:
        # Which of them it is the end of is not known.
        for call in calls:
            if not call.cut_off:
                _mark_unclear(call, UNCLEAR_END)
    return calls


@dataclass(frozen=True)
class _Block:
    """A ``<tool_call>`` block in a reply's text, from start to end."""

    start: int
    end: int
    body: str
    closed: bool  # it has its </tool_call>
    # A call opens inside this one, in what can only be a value of it. body
    # then stops at the first </tool_call>, and end is after the last.
    holds_a_call: bool = False


def _blocks(content: str) -> list[_Block]:
    """The ``<tool_call>`` blocks in a reply. Each ends at the first
    ``</tool_call>`` that can end it (_ends_block), or else at the first."""
    blocks: list[_Block] = []
    position = 0
    while (start := content.find(TOOL_CALL_OPEN, position)) != -1:
        begin = start + len(TOOL_CALL_OPEN)
        closes = [m.start() for m in re.finditer(TOOL_CALL_CLOSE, content[begin:])]
        rest = content[begin:]
        if not closes:
            blocks.append(_Block(start, len(content), rest, closed=False))
            break
        ends = next((at for at in closes if _ends_block(rest[:at])), None)
        first = closes[0]
        nested = ends is None and _holds_a_call(rest[:first])
        stop = ends if ends is not None else closes[-1] if nested else first
        position = begin + stop + len(TOOL_CALL_CLOSE)
        body = rest[: first if nested else stop]
        blocks.append(_Block(start, position, body, True, nested))
    return blocks


def _holds_a_call(body: str) -> bool:
    """Whether a call opens inside a block's call: not after its
    ``</function>``, where it is the next one, of a block that was left open."""
    return any(
        not body[: match.start()].rstrip().endswith("</function>")
        for match in _CALL_START.finditer(body)
    )


def _ends_block(body: str) -> bool:
    """Whether a ``</tool_call>`` after body, a block's text so far, ends the
    block, and is not text in one of its values (#490)."""
    body = body.strip()
    if body.startswith("{"):
        in_string = re.sub(r"\\.", "", body, flags=re.DOTALL).count('"') % 2
        if not (in_string or TOOL_CALL_CLOSE in body or _holds_a_call(body)):
            return True
        try:
            json.loads(body)
        except (ValueError, RecursionError):
            return False
        return True
    if _holds_a_call(body):
        return False
    if body.startswith("<function="):
        return body.endswith(("</function>", "</parameter>"))
    return TOOL_CALL_CLOSE not in body


def _mark_cut_off(call: ToolCall) -> None:
    call.cut_off, call.parse_error, call.note = True, CUT_OFF, ""


# Keys models use for the tool's name: Qwen3-4B sometimes writes "function".
NAME_KEYS = ("name", "function", "tool", "tool_name")
_NAME_IN_TEXT = re.compile(r'"(?:name|function|tool|tool_name)"\s*:\s*"([\w.-]+)"')


def _parse_json_call(body: str, repair: bool = True) -> ToolCall | None:
    """One JSON tool call; None when no tool name can be found in it.

    repair: put right the slips that :func:`load_json` can. Never for a call
    that may have been cut off at the token limit: it is only part of one.
    """
    try:
        data, note = load_json(body) if repair else (json.loads(body), "")
    except json.JSONDecodeError as exc:
        # Broken JSON with a readable name: tell the model to try again.
        if match := _NAME_IN_TEXT.search(body):
            return ToolCall(
                id=new_call_id(),
                name=match.group(1),
                arguments={},
                raw_arguments=body,
                parse_error=f"the tool call is not valid JSON ({exc.msg})",
            )
        return None
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("function"), dict):  # OpenAI's nested shape
        data = data["function"]
    name = next((data[k] for k in NAME_KEYS if isinstance(data.get(k), str)), None)
    if not name:
        return None
    raw = data.get("arguments", data.get("parameters", {}))
    arguments, error, arguments_note = parse_arguments(raw, repair=repair)
    return ToolCall(
        id=new_call_id(),
        name=name,
        arguments=arguments,
        raw_arguments=json.dumps(arguments),
        parse_error=error,
        note=note or arguments_note,
    )


def _parse_python_call(
    body: str, tools: Sequence[dict[str, Any]] | None
) -> ToolCall | None:
    """A call written as Python, ``name(key=value, ...)``; None if it is not one.

    Qwen3.5 wrote ``edit_file(file_path="inventory.py", old_text="...",
    new_text="...")`` in a ``<tool_call>``, which was read as no call at all
    (#224). Only text that parses as one call and nothing else, of a tool
    among tools, is read: code with a call in it is not such text, and a name
    that is not a tool's leaves it unread. Its arguments are then read as
    they would be from JSON, with a model's usual names for parameters read
    as Hearth's (rename_aliases).

    Each argument must be a keyword argument whose value is written out: a
    string, number, True, False, None, or a list or dict of those. A string
    must have no backslash in it, since a model may or may not mean ``\\n``
    as a new line, and a write_file of a whole file read the wrong way would
    be written wrong. Nor may two strings run together, as ``"a" "b"`` does:
    that is how one value with quote marks in it parses. A value with a
    quote mark in it can also end early and leave its rest read as another
    argument, so a name given twice, or one the tool does not have, is not
    read either. A call of a tool whose arguments are not all such is a call
    with a parse error that says which is not, so that it is sent back, not
    run.
    """
    if not _PYTHON_CALL.match(body):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "invalid escape sequence"
            tree = ast.parse(body, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    node = tree.body
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
        return None
    name = node.func.id
    declared = _declared_parameters(tools, name)
    if declared is None:
        return None
    pairs: list[tuple[str, Any]] = []
    problem = ""
    names = [keyword.arg for keyword in node.keywords]
    if node.args or None in names:
        problem = "an argument is given without its name"
    elif len(set(names)) < len(names):
        problem = "a parameter is given twice"
    elif _strings_run_together(body):
        problem = (
            "two strings run together in it, which is how one value with quote "
            "marks in it is read"
        )
    for keyword in node.keywords:
        if problem or keyword.arg is None:
            break
        value, problem = _python_value(body, keyword.arg, keyword.value)
        pairs.append((keyword.arg, value))
    if not problem:
        pairs, renamed = rename_aliases(pairs, declared)
        # A name the tool lacks: a value with a quote mark in it may have
        # ended early, its text after the mark read as another argument.
        readable = declared | line_range_names(declared)
        if unknown := [key for key, _ in pairs if key not in readable]:
            problem = unknown_names(name, unknown, declared)
    if problem:
        return ToolCall(
            id=new_call_id(),
            name=name,
            arguments={},
            raw_arguments="{}",
            parse_error=f"it was written as a Python call, {name}(...), and {problem}",
            form=PYTHON,
        )
    arguments = dict(pairs)
    return ToolCall(
        id=new_call_id(),
        name=name,
        arguments=arguments,
        raw_arguments=json.dumps(arguments),
        note=alias_note(name, renamed),
        form=PYTHON,
    )


def _python_value(source: str, key: str, node: ast.expr) -> tuple[Any, str]:
    """A Python call's argument as (value, ""), or (None, what is wrong with it)."""
    segment = ast.get_source_segment(source, node) or "\\"
    if "\\" in segment:
        return None, (
            f"the value of {key} holds a backslash, which can be read more than one way"
        )
    if "\r" in segment:
        # Python reads a carriage return in a string as a new line.
        return None, f"the value of {key} holds a carriage return, which is not kept"
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        value = ...  # not written out: a name, a call, a sum
    if not _plain(value):
        return None, (
            f"the value of {key} is not a string, number, True, False, None, or a "
            "list or dict of those"
        )
    try:
        json.dumps(value)
    except (ValueError, RecursionError):  # a number too long to write out
        return None, f"the value of {key} is too long a number"
    return value, ""


def _plain(value: Any) -> bool:
    """Whether value is one that JSON can hold as it is."""
    if value is None or isinstance(value, (str, int)):  # bool is an int
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(map(_plain, value))
    if isinstance(value, dict):
        return all(isinstance(k, str) and _plain(v) for k, v in value.items())
    return False  # a tuple, a set, bytes, a complex number


def _strings_run_together(source: str) -> bool:
    """Whether two string literals in source follow each other with nothing
    between them but space or comments (``"a" "b"``)."""
    skip = {tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT}
    previous = None
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type in skip:
                continue
            if token.type == tokenize.STRING and previous == tokenize.STRING:
                return True
            previous = token.type
    except (tokenize.TokenError, SyntaxError):
        # Not expected of text ast has parsed; refused rather than guessed.
        return True
    return False


def _parse_xml_calls(
    body: str,
    tools: Sequence[dict[str, Any]] | None = None,
    open_ended: bool = False,
) -> list[ToolCall]:
    """The calls in a block. open_ended: the reply ran out of tokens in it."""
    calls: list[ToolCall] = []
    unclear = False
    for function in _XML_FUNCTION.finditer(body):
        name = function.group(1)
        attributes, unread = _attribute_parameters(function.group(2))
        if attributes is not None and not function.group(0).endswith("</function>"):
            # A value may hold "</tool_call>, which ends the block early and
            # leaves what looks like whole parameters before it.
            attributes, unread = None, ATTRIBUTES_UNENDED
        if attributes is not None:
            # Each value's closing quote was seen, and nothing is left over.
            pairs, last_closed, stray = attributes, True, False
        else:
            pairs, last_closed, stray = _xml_parameters(function.group(2))
        # A name the tool does not declare: a value may have held
        # "</parameter>\n<parameter=offset>", which write_file would ignore
        # and write the part before it. Only XML-style calls are read so;
        # names that adapt reads come from gpt-oss, in Harmony. A model's
        # usual name for a parameter (file_path) is read as Hearth's first,
        # and a line range (offset_start) is left for read_file's adapt.
        declared = _declared_parameters(tools, name)
        renamed: list[tuple[str, str]] = []
        unknown: list[str] = []
        if declared is not None:
            pairs, renamed = rename_aliases(pairs, declared)
            readable = declared | line_range_names(declared)
            unknown = [key for key, _ in pairs if key not in readable]
        # Run to the end of the block with a </function> in it: either a value
        # holds one and the call's own is missing, or text follows the call
        # in a reply that left out </tool_call>. Which is not known.
        if not function.group(0).endswith("</function>") and (
            "</function>" in function.group(2)
        ):
            stray = True
        # The name can be a tag in a value only if a value comes before it:
        # in this call, or the last of the call before. As the first
        # parameter of a block's first call, it is only a name the tool
        # lacks, and the error says only that (#257). Unless it is attribute
        # text that could not be read (path="a.py"), which is what went wrong.
        only_names = (
            bool(unknown)
            and not stray
            and not unread
            and not calls
            and not any(key in unknown for key, _ in pairs[1:])
        )
        stray = stray or bool(unknown)
        bare = None
        # Not in attribute text that could not be read: a value of it may
        # hold <path>x</path>, and the call would be read from that.
        if not pairs and not unread and (bare := _bare_parameter(tools, name)):
            pairs, left = _bare_parameters(function.group(2), bare)
            stray = left if pairs else stray
        arguments = {
            key: _xml_value(
                value,
                is_text=_is_text_parameter(tools, name, key),
                quoted=attributes is not None,
                containers=_containers(tools, name, key),
            )
            for key, value in pairs
        }
        call = ToolCall(
            id=new_call_id(),
            name=name,
            arguments=arguments,
            raw_arguments=json.dumps(arguments),
            note=alias_note(name, renamed),
            form=ATTRIBUTES if attributes is not None else "",
        )
        calls.append(call)
        # Text outside the parameters: a value held a closing tag where it
        # could also end. Any call in the block, before this one or after it,
        # may then be part of that value, so none of them runs (#103).
        if stray and not unclear:
            unclear = True
            for earlier in calls:
                _mark_unclear(earlier)
        elif unclear:
            _mark_unclear(call)
        # Told only that a value may hold a closing tag, Qwen3.5 sent the
        # same edit_file, with old_content for old_text, five times (#58).
        if unknown and call.parse_error == UNCLEAR_XML and declared is not None:
            call.parse_error = (
                unknown_names(name, unknown, declared)
                if attributes is not None or only_names
                else unknown_parameters(name, unknown, declared)
            )
        # Written as attributes but not readable so: that is what went
        # wrong, not a closing tag in a value (#224).
        if unread and (call.parse_error or "").startswith(UNCLEAR_XML):
            call.parse_error = ATTRIBUTES_UNREAD.format(reason=unread)
            call.form = ATTRIBUTES
        # From the first call that stops short, nothing in the block can be
        # trusted: what looks like a later call may be text in its content.
        if open_ended and (
            _stops_short(function, bare, last_closed)
            or (len(calls) > 1 and calls[-2].cut_off)
        ):
            _mark_cut_off(calls[-1])
    return calls


def _declared_parameters(
    tools: Sequence[dict[str, Any]] | None, tool: str
) -> set[str] | None:
    """The parameter names the schemas in tools give tool; None if not among them."""
    found = [set(keys) for name, keys in map(_properties, tools or ()) if name == tool]
    return set().union(*found) if found else None


def _mark_unclear(call: ToolCall, error: str | None = None) -> None:
    call.arguments, call.raw_arguments = {}, "{}"
    call.parse_error, call.cut_off, call.note = error or UNCLEAR_XML, False, ""


# The parse_error of an XML-style call whose values cannot be told apart.
UNCLEAR_XML = (
    "its text could not be read as <parameter=name>value</parameter> pairs; a "
    "value may hold </parameter> or </function>"
)
# The parse_error of a call that may end later than where it was read to, or
# that may be text in the value of another (#490).
UNCLEAR_END = (
    "where it ends could not be told; a value may hold </tool_call> or a whole "
    "tool call, or a closing tag may be missing"
)


def unknown_parameters(tool: str, unknown: Sequence[str], declared: set[str]) -> str:
    """UNCLEAR_XML for a call that gives names its tool does not have."""
    return f"{UNCLEAR_XML}, or {unknown_names(tool, unknown, declared)}"


def unknown_names(tool: str, unknown: Sequence[str], declared: set[str]) -> str:
    """The parse_error of a call whose only fault is names its tool lacks."""
    return (
        f"{UNKNOWN_NAME} {tool} does not have ({', '.join(unknown)}): "
        f"its parameters are {', '.join(sorted(declared))}"
    )


# How unknown_names starts: the agent tells the model to use those names.
UNKNOWN_NAME = "a parameter has a name"


# The parse_error of a call whose parameters were written as attributes
# (<parameter=name="value") and could not all be read so, with the reason.
ATTRIBUTES_UNREAD = (
    'its parameters were written as <parameter=name="value", and {reason}'
)
ATTRIBUTE_ESCAPED = "a value holds a backslash, which can be read more than one way"
ATTRIBUTE_TWICE = "a parameter is given twice"
ATTRIBUTE_LEFT_OVER = "not all of its text could be read that way"
ATTRIBUTES_MIXED = "some as <parameter=name>value</parameter> too"
ATTRIBUTES_UNENDED = (
    "no </function> follows them, so the last value may go on past where it seems "
    "to end"
)


def _attribute_parameters(text: str) -> tuple[list[tuple[str, str]] | None, str]:
    """A call's parameters written as attributes, ``<parameter=name="value"``.

    Qwen3.5 wrote edit_file so, with no closing tags but one at the end, and
    it was read as a call with no arguments, refused as a value that may
    hold a closing tag (#224). Returns (pairs, "") when the text is such
    parameters and nothing else; (None, why) when it is written so but
    cannot be read that way, as when it has ``<parameter=name>`` in it too
    (the why is used only if the call cannot be read as XML either); and
    (None, "") when it is not written so.

    Each value must be in double quotes with no quote mark or backslash in
    it, and may be followed by ``>`` and ``</parameter>``: then there is one
    way to read it. A value with ``\\"`` or ``\\n`` in it could be meant as
    written or as escapes, so it is not read, nor is a name given twice.
    Anything else between the parameters leaves them all unread: a value
    with a quote mark in it ends early, and the text after it is left over.
    The call must also end with ``</function>`` (_parse_xml_calls): a value
    with ``"</tool_call>`` in it ends the block there, and what is left
    before it can look like whole parameters.
    """
    if not _XML_ATTRIBUTE_OPEN.search(text):
        return None, ""
    if _XML_NAMED_OPEN.search(text):
        # Read as an XML-style call, which a value may hold such text in;
        # if it cannot be read so, this is what was seen.
        return None, ATTRIBUTES_MIXED
    pairs = _attributes(text, _XML_ATTRIBUTE)
    if pairs is None:
        escaped = _attributes(text, _XML_ATTRIBUTE_ESCAPED) is not None
        return None, ATTRIBUTE_ESCAPED if escaped else ATTRIBUTE_LEFT_OVER
    if len({key for key, _ in pairs}) < len(pairs):
        return None, ATTRIBUTE_TWICE
    return pairs, ""


def _attributes(text: str, pattern: re.Pattern[str]) -> list[tuple[str, str]] | None:
    """The attribute-style parameters that make up all of text, or None."""
    pairs: list[tuple[str, str]] = []
    position = len(text) - len(text.lstrip())
    while position < len(text):
        match = pattern.match(text, position)
        if match is None:
            return None
        pairs.append((match.group(1), match.group(2)))
        position = match.end()
    return pairs or None


# Names models give Hearth's parameters. Qwen3.5 wrote file_path for path,
# and old_content and new_content for edit_file's old_text and new_text:
# taken for text that held a closing tag, its edit was refused, and it sent
# the same call until it gave up (#58). It also wrote length for read_file's
# limit. old_string and new_string are what other tools call them. gpt-oss's
# repo_browser.search and repo_browser.grep give grep's pattern as query, and
# Qwen3.5 called file_write with file_content (#175).
PARAMETER_ALIASES = {
    "file_path": "path",
    "old_content": "old_text",
    "new_content": "new_text",
    "old_string": "old_text",
    "new_string": "new_text",
    "length": "limit",
    "query": "pattern",
    "file_content": "content",
}

# A range of lines by its first and last line, which a tool that takes an
# offset reads as offset and limit (ReadFileTool.adapt). gpt-oss asks for one
# in its own open_file as line_start and line_end (#114); Qwen3.5 wrote
# offset_start and offset_end (#58).
LINE_RANGES = (
    ("line_start", "line_end"),
    ("start_line", "end_line"),
    ("offset_start", "offset_end"),
)


def line_range_names(declared: Iterable[str]) -> set[str]:
    """The line-range names a tool with these parameters reads, if any."""
    if "offset" not in set(declared):
        return set()
    return {name for pair in LINE_RANGES for name in pair}


def rename_aliases(
    pairs: Sequence[tuple[str, Any]], declared: Iterable[str]
) -> tuple[list[tuple[str, Any]], list[tuple[str, str]]]:
    """pairs with each alias the tool does not declare given the name it
    stands for, when the tool declares that and it is not given as well.
    Returns the pairs and the (alias, name) renamed."""
    names = set(declared)
    given = {key for key, _ in pairs}
    renamed: list[tuple[str, str]] = []
    result: list[tuple[str, Any]] = []
    for key, value in pairs:
        target = PARAMETER_ALIASES.get(key)
        if key not in names and target in names and target not in given:
            renamed.append((key, target))
            given.add(target)
            key = target
        result.append((key, value))
    return result, renamed


def alias_note(tool: str, renamed: Sequence[tuple[str, str]]) -> str:
    """The note for the model on parameters read under Hearth's names."""
    if not renamed:
        return ""
    aliases = ", ".join(alias for alias, _ in renamed)
    names = ", ".join(name for _, name in renamed)
    return f"({tool} has no {aliases}: read as {names}.)"


def _xml_parameters(text: str) -> tuple[list[tuple[str, str]], bool, bool]:
    """A call's ``<parameter=key>value</parameter>`` pairs, in order.

    Returns the pairs, whether the last value had its closing tag, and
    whether the call is unclear: text left outside the pairs (or text but no
    pairs), or a name given twice, as when a value holds
    ``</parameter>\n<parameter=content>``. Each shows that a value was read
    as ending too soon. A value ends at the first ``</parameter>``
    that the next parameter or the end of the call follows: a file's
    content can hold ``</parameter>`` itself, as Hearth's own files do.
    """
    pairs: list[tuple[str, str]] = []
    position, closed, stray = 0, False, False
    while opening := _XML_PARAMETER_OPEN.search(text, position):
        stray = (
            stray
            or bool(text[position : opening.start()].strip())
            or any(key == opening.group(1) for key, _ in pairs)
        )
        value = _XML_VALUE_CLOSED.match(text, opening.end())
        closed = value is not None
        value = value or _XML_VALUE_OPEN.match(text, opening.end())
        assert value is not None  # the open pattern matches anywhere
        pairs.append((opening.group(1), value.group(1)))
        position = value.end()
    stray = stray or bool(text[position:].strip())
    return pairs, closed, stray


def _bare_parameter(
    tools: Sequence[dict[str, Any]] | None, tool: str
) -> re.Pattern[str] | None:
    """A parameter opened with its bare name, as ``<path>`` for
    ``<parameter=path>``, by the names the tool declares.

    Qwen3.5 sometimes writes ``<path>\\nreport.py\\n</parameter>``, and its
    read_file call came back with no arguments: 10 times in 20 fix-root-cause
    runs, each a step lost (#140). The pattern is used only for a call with
    no ``<parameter=`` in it, so that text such as ``<content>`` inside a
    well-formed call's value stays text. In a bare call, a value ends only
    at a closing tag, not where another name opens: a file's content can
    hold ``<path>x</path>``, and ended there, it wrote ``<root>`` to x. It
    can hold ``<content>x</content>`` too, so, as in a well-formed call, the
    closing tag is one that a tag or the end of the call follows (#490). For a
    tool that is not among the schemas, any tool's parameter names count,
    as in _is_text_parameter.
    """
    declared = [
        (name, list(properties)) for name, properties in map(_properties, tools or ())
    ]
    keys = [key for name, keys in declared if name == tool for key in keys] or [
        key for _, keys in declared for key in keys
    ]
    if not keys:
        return None
    names = "|".join(map(re.escape, sorted(set(keys), key=len, reverse=True)))
    return re.compile(
        rf"<({names})>(.*?)(?:(?:</parameter>|</\1>)(?=\s*(?:<[A-Za-z_]\w*>|\Z))|\Z)",
        re.DOTALL,
    )


def _bare_parameters(
    text: str, bare: re.Pattern[str]
) -> tuple[list[tuple[str, str]], bool]:
    """A call's parameters opened with their bare names, and whether the call
    is unclear: text left outside them, or a name given twice. Each shows
    that a value ended too soon, at a tag in it (#490)."""
    pairs: list[tuple[str, str]] = bare.findall(text)
    twice = len({key for key, _ in pairs}) < len(pairs)
    return pairs, twice or bool(bare.sub("", text).strip())


def _stops_short(
    function: re.Match[str], bare: re.Pattern[str] | None, last_closed: bool
) -> bool:
    """Whether an XML-style call lacks its closing tag or its last parameter's.

    A </function> alone does not show that the call is whole: the content of
    a file can hold one, as this project's own files do. bare is the pattern
    a call without ``<parameter=`` was read with, if any: a bare parameter
    (``<path>``) may also close with its own name. last_closed says whether
    a ``<parameter=`` call's last value had its closing tag.
    """
    if not function.group(0).endswith("</function>"):
        return True
    if bare is None:
        return bool(_XML_PARAMETER_OPEN.search(function.group(2))) and not last_closed
    parameters = list(bare.finditer(function.group(2)))
    if not parameters:
        return False
    last = parameters[-1]
    return not last.group(0).endswith(("</parameter>", f"</{last.group(1)}>"))


def _xml_value(
    text: str,
    is_text: bool = False,
    quoted: bool = False,
    containers: tuple[type, ...] = (),
) -> Any:
    """A parameter's value: JSON when it parses as a number, list and so on.

    Not when the tool takes text there. The content of a file can be JSON
    too: read as JSON, `{"debug": true}` reached write_file as a dict and was
    written as `{'debug': True}`, and a new_text of `null` as `None` (#83).
    But where the tool also takes a list or an object (containers), a value
    that parses as one is one: Home Assistant's domain takes a string or a
    list, and `["light"]` kept as text matched no domain (#256).
    A value written in quotes (quoted) keeps the new lines at its ends: the
    quotes, not the tags' lines, say where it starts and ends.
    """
    value = text if quoted else text.removeprefix("\n").removesuffix("\n")
    if is_text and not containers:
        return value
    try:
        decoded = json.loads(value)
    except (ValueError, RecursionError):  # not JSON, or a number too long
        return value
    if is_text:
        return decoded if isinstance(decoded, containers) else value
    return value if isinstance(decoded, str) else decoded


def read_text_value(text: str, spec: Any) -> Any:
    """A value that came as text, read as an XML-style call's is for a
    parameter with the schema spec: `[{"a": 1}]` as a list where it takes one,
    and as it is where it takes only text. Python's True and False, which
    Qwen3.5 writes, are read too."""
    is_text = _takes_text(spec)
    if not is_text and text.strip() in ("True", "False"):
        return text.strip() == "True"
    takes = _takes_containers(spec)
    containers = tuple(kind for kind in (list, dict) if kind in takes)
    return _xml_value(text, is_text, quoted=True, containers=containers)


def _is_text_parameter(
    tools: Sequence[dict[str, Any]] | None, tool: str, key: str
) -> bool:
    """Whether the schemas in tools declare the parameter key of tool a string.

    For a tool that is not among them (Qwen3.5 makes up names such as
    create_file, and the agent may run the tool that was meant), whether
    every tool with a parameter of that name declares it a string.
    """
    specs = _parameter_specs(tools, tool, key)
    return bool(specs) and all(_takes_text(spec) for spec in specs)


def _containers(
    tools: Sequence[dict[str, Any]] | None, tool: str, key: str
) -> tuple[type, ...]:
    """list and dict, for each that the parameter key of tool takes.

    As in _is_text_parameter, for a tool that is not among them, what every
    tool with a parameter of that name takes.
    """
    specs = _parameter_specs(tools, tool, key)
    return tuple(
        kind
        for kind in (list, dict)
        if specs and all(kind in _takes_containers(spec) for spec in specs)
    )


def _parameter_specs(
    tools: Sequence[dict[str, Any]] | None, tool: str, key: str
) -> list[Any]:
    """The schemas of the parameter key: tool's own, or any tool's if it has
    none."""
    declared = [
        (name, properties[key])
        for name, properties in map(_properties, tools or ())
        if key in properties
    ]
    own = [spec for name, spec in declared if name == tool]
    return own or [spec for _, spec in declared]


def _takes_containers(spec: Any) -> set[type]:
    """list for a schema that lets a parameter be an array, dict for an
    object, through anyOf and oneOf too."""
    if not isinstance(spec, dict):
        return set()
    kind = spec.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    found: set[type] = {
        t for t, name in ((list, "array"), (dict, "object")) if name in kinds
    }
    for key in ("anyOf", "oneOf"):
        options = spec.get(key)
        if isinstance(options, list):
            for option in options:
                found |= _takes_containers(option)
    return found


def _properties(tool: Any) -> tuple[str, dict[str, Any]]:
    """A tool schema's name and parameters; an editor can send anything."""
    function = tool.get("function") if isinstance(tool, dict) else None
    if not isinstance(function, dict):
        return "", {}
    parameters = function.get("parameters")
    properties = parameters.get("properties") if isinstance(parameters, dict) else {}
    name = function.get("name")
    return (
        name if isinstance(name, str) else "",
        properties if isinstance(properties, dict) else {},
    )


def _takes_text(spec: Any) -> bool:
    """Whether a parameter's schema lets it be a string.

    Editors send `"anyOf": [{"type": "string"}, {"type": "null"}]` for a
    string that may be left out, and an enum of names with no type at all.
    """
    if not isinstance(spec, dict):
        return False
    kind = spec.get("type")
    if kind == "string" or (isinstance(kind, list) and "string" in kind):
        return True
    for key in ("anyOf", "oneOf"):
        options = spec.get(key)
        if isinstance(options, list) and any(_takes_text(o) for o in options):
            return True
    names = spec.get("enum")
    return (
        kind is None
        and isinstance(names, list)
        and bool(names)
        and all(isinstance(name, str) for name in names)
    )


def _text_call_cut_off(text: str) -> bool:
    """Whether a reply that ran out of tokens stopped inside a call it wrote."""
    return any(c.cut_off for c in parse_text_tool_calls(text, cut_short=True))


def parse_harmony(text: str) -> tuple[str, str, list[ToolCall]]:
    """Split a Harmony-format reply into (thinking, answer, tool calls)."""
    thinking: list[str] = []
    answer: list[str] = []
    calls: list[ToolCall] = []
    for header, body in _HARMONY.findall(text):
        channel_match = _HARMONY_CHANNEL.search(header)
        channel = channel_match.group(1) if channel_match else ""
        recipient = _HARMONY_RECIPIENT.search(header)
        if recipient:
            arguments, error, note = parse_arguments(body.strip())
            calls.append(
                ToolCall(
                    id=new_call_id(),
                    name=recipient.group(1),
                    arguments=arguments,
                    raw_arguments=json.dumps(arguments)
                    if note
                    else body.strip() or "{}",
                    parse_error=error,
                    note=note,
                )
            )
        elif channel == "final":
            answer.append(body.strip())
        else:  # analysis, or commentary meant for the user
            thinking.append(body.strip())
    return "\n".join(t for t in thinking if t), "\n".join(answer), calls


def is_harmony_model(model: str) -> bool:
    return model.lower().startswith("gpt-oss")


def begins_as_harmony(text: str) -> bool | None:
    """Whether a reply is in the Harmony format: it begins with a header, which
    ends at ``<|message|>``. None while too little of it has come to tell, as
    when the stream has cut a marker in two."""
    # A space may follow a marker: "<|channel|> final".
    start = re.sub(r"(?<=\|>)\s+", "", text.lstrip())
    if start.startswith(HARMONY_STARTS):
        if HARMONY_MESSAGE in start[:HARMONY_HEADER]:
            return True
        return None if len(start) < HARMONY_HEADER else False
    return None if any(s.startswith(start) for s in HARMONY_STARTS) else False


def thinks_first(model: str) -> bool:
    """True for models whose replies open with thinking and no ``<think>`` tag.

    Seen from Qwen3.5 on the NPU backend, which leaves the thinking in the
    content.
    """
    name = model.lower()
    return name.startswith("qwen3.5") and name.endswith("-npu")


def flatten_tool_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rewrite tool calls and results as plain messages, for Harmony models.

    Each tool result becomes a user message that names the call it answers.
    The assistant's tool-call messages are dropped (keeping any text in them):
    the chat template would render them as final answers, and then gpt-oss
    takes every result for a new request and starts the task over.
    """
    calls: dict[str, str] = {}
    flat: list[dict[str, Any]] = []
    for message in messages:
        tool_calls = message.get("tool_calls") or []
        if message["role"] == "assistant" and tool_calls:
            for call in tool_calls:
                function = call.get("function") or {}
                arguments = function.get("arguments") or "{}"
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments)
                calls[str(call.get("id"))] = f"{function.get('name')}({arguments})"
            if message.get("content"):
                flat.append({"role": "assistant", "content": message["content"]})
        elif message["role"] == "tool":
            call_text = calls.get(str(message.get("tool_call_id")), "a tool")
            flat.append(
                {
                    "role": "user",
                    "content": f"[You called {call_text}. Result:]\n"
                    f"{message['content']}",
                }
            )
        else:
            flat.append(message)
    return flat


def split_thinking(text: str, opened: bool = False) -> tuple[str, str]:
    """Split ``<think>thinking</think>answer`` into (thinking, answer).

    Only a reply that starts with ``<think>`` has thinking, or with opened,
    one whose chat template already wrote that tag (``thinks_first``), as in
    ThinkingFilter. A ``</think>`` anywhere else is text: a model that does
    not think, working on Hearth's own llm.py, greps for "</think>", and the
    call was cut in two and lost (#88). The first ``</think>`` ends the
    thinking, so that one further on, in the answer or in a tool call's
    arguments, stays where it is.
    """
    start = text.lstrip()
    if start.startswith(THINK_OPEN):
        text, opened = start[len(THINK_OPEN) :], True
    if not opened or THINK_CLOSE not in text:
        return "", text
    thinking, _, answer = text.partition(THINK_CLOSE)
    return thinking.strip(), answer


_ROLE_LINE = re.compile(r"^[ \t]*(user|assistant|system)[ \t]*$", re.MULTILINE)


def strip_leaked_turns(text: str) -> str:
    """Drop the start of a made-up next turn from the end of a reply.

    A small model sometimes ends its turn and goes on to write the next one,
    which arrives as a bare role name on its own line and then short lines
    ("...using edit_file.\nuser\n\nuser\nuser"). When the reply ends on a role
    line, it is cut from the first role line after which no line is longer
    than a few words.
    """
    lines = text.rstrip().splitlines()
    if not lines or not _ROLE_LINE.fullmatch(lines[-1]):
        return text
    for match in _ROLE_LINE.finditer(text):
        rest = text[match.end() :]
        if all(len(line.strip()) <= 30 for line in rest.splitlines()):
            return text[: match.start()].rstrip()
    return text


def strip_tool_call_text(content: str) -> str:
    for block in reversed(_blocks(content)):
        content = content[: block.start] + content[block.end :]
    return content.replace(TOOL_CALL_CLOSE, "").strip()


class ToolCallTextFilter:
    """Hides ``<tool_call>...</tool_call>`` spans from streamed text.

    Text that might be the start of a tag is held back until it can be decided.
    So is what follows a ``</tool_call>`` that may be text in a call's value.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._inside = False
        self._hidden = ""  # the text of the block it is inside

    def feed(self, text: str) -> str:
        self._buffer += text
        out: list[str] = []
        while self._buffer:
            if self._inside:
                end = self._buffer.find(TOOL_CALL_CLOSE)
                if end == -1:
                    keep = _partial_suffix(self._buffer, TOOL_CALL_CLOSE)
                    self._hidden += self._buffer[: len(self._buffer) - keep]
                    self._buffer = self._buffer[len(self._buffer) - keep :]
                    break
                self._hidden += self._buffer[:end]
                self._buffer = self._buffer[end + len(TOOL_CALL_CLOSE) :]
                if _ends_block(self._hidden):
                    self._inside, self._hidden = False, ""
                else:
                    self._hidden += TOOL_CALL_CLOSE
                continue
            # A stray closing tag (the NPU backend sometimes repeats it).
            if self._buffer.startswith(TOOL_CALL_CLOSE):
                self._buffer = self._buffer[len(TOOL_CALL_CLOSE) :]
                continue
            start = self._buffer.find("<")
            if start == -1:
                out.append(self._buffer)
                self._buffer = ""
                break
            out.append(self._buffer[:start])
            self._buffer = self._buffer[start:]
            if self._buffer.startswith(TOOL_CALL_OPEN):
                self._buffer = self._buffer[len(TOOL_CALL_OPEN) :]
                self._inside = True
                continue
            if _could_become_tag(self._buffer):
                break
            out.append(self._buffer[0])
            self._buffer = self._buffer[1:]
        return "".join(out)

    def flush(self) -> str:
        text = self._buffer
        if self._inside:
            text = strip_tool_call_text(TOOL_CALL_OPEN + self._hidden + text)
        self._buffer = self._hidden = ""
        self._inside = False
        return text


class ThinkingFilter:
    """Splits a streamed reply into thinking and answer.

    Thinking runs from a ``<think>`` that starts the reply to the first
    ``</think>``. With ``opened`` the reply is thinking from its first
    character, as it is when the chat template has already written the opening
    tag. Text that might be part of a tag is held back until it can be decided.
    So is thinking from a ``<tool_call>`` on, until a ``</think>`` shows that it
    was only thinking: in thinking that never closes it is a call, and hidden.
    """

    def __init__(self, opened: bool = False) -> None:
        self.opened = opened
        self._held = ""
        self._searched = 0  # how much of _held is known to hold no </think>
        self._thinking: bool | None = None  # None until the start is decided

    def feed(self, text: str) -> tuple[str, str]:
        """Returns the (thinking, answer) text that can be shown now."""
        if self._thinking is False:
            return "", text
        self._held += text
        if self._thinking is None:
            start = self._held.lstrip()
            if start.startswith(THINK_OPEN):
                self._thinking, self._held = True, start[len(THINK_OPEN) :]
            elif THINK_OPEN.startswith(start):
                return "", ""  # nothing yet, or what may become the tag
            elif self.opened:
                self._thinking = True
            else:
                self._thinking, answer, self._held = False, self._held, ""
                return "", answer
        end = self._held.find(THINK_CLOSE, self._searched)
        if end != -1:
            thinking, answer = self._held[:end], self._held[end + len(THINK_CLOSE) :]
            self._thinking, self._held = False, ""
            return thinking, answer
        end = self._held.find(TOOL_CALL_OPEN)
        if end == -1:
            tags = (THINK_CLOSE, TOOL_CALL_OPEN)
            end = len(self._held) - max(_partial_suffix(self._held, t) for t in tags)
        thinking, self._held = self._held[:end], self._held[end:]
        self._searched = max(len(self._held) - len(THINK_CLOSE), 0)
        return thinking, ""

    def flush(self) -> tuple[str, str]:
        """The (thinking, answer) text still held back when the stream ends."""
        held, self._held = self._held, ""
        thinking = self.opened if self._thinking is None else self._thinking
        return (strip_tool_call_text(held), "") if thinking else ("", held)


class HarmonyTextFilter:
    """Shows only the ``final`` channel of a streamed Harmony reply."""

    def __init__(self) -> None:
        self._text = ""
        self._shown = 0

    def feed(self, text: str) -> str:
        self._text += text
        # Hold back a possible partial "<|..." marker at the end.
        cut = self._text.rfind("<|")
        complete = (
            self._text if cut == -1 or "|>" in self._text[cut:] else (self._text[:cut])
        )
        answer = parse_harmony(complete)[1]
        new = answer[self._shown :]
        self._shown = len(answer)
        return new

    def flush(self) -> str:
        answer = parse_harmony(self._text)[1]
        return answer[self._shown :]


def _could_become_tag(text: str) -> bool:
    return any(
        tag.startswith(text) and len(text) < len(tag)
        for tag in (TOOL_CALL_OPEN, TOOL_CALL_CLOSE)
    )


def _partial_suffix(text: str, tag: str) -> int:
    """Length of the longest suffix of text that is a proper prefix of tag."""
    for size in range(min(len(tag) - 1, len(text)), 0, -1):
        if tag.startswith(text[-size:]):
            return size
    return 0


def json_body(body: dict[str, Any] | None) -> dict[str, Any]:
    """The arguments that have httpx send body as JSON; none for no body.

    httpx's own json= fails on a character UTF-8 has no bytes for, such as one
    in a file's name, and so did every later request of the conversation
    (#395). Any other body is sent as json= sends it, to the byte: a server
    reuses its work on a prompt only while the start of it stays the same.
    """
    if body is None:
        return {}
    text = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return {
        "content": encode_text(text),
        "headers": {"Content-Type": "application/json"},
    }


class ChatClient:
    """What Hearth needs from a model server, and the streaming they share.

    Subclasses say how to ask a server about its models and how to send it a
    chat; each turns the reply into OpenAI-style chunks for ``_collect_stream``.
    """

    name = "the model server"  # for messages: "Cannot reach Lemonade at ..."
    backend = ""  # the HEARTH_BACKEND value that picks this client
    default_model = ""
    # The context budget when none was chosen; None keeps Settings' own.
    default_context_budget: int | None = None
    # Whether a file's older pages are replaced by a note as the model reads
    # on in it: Settings.replace_older_pages on this server.
    replaces_older_pages = True
    # Whether the server leaves out a tool call the token limit cut short, so
    # that the reply ends at the limit with no call, and at most a few words
    # from before it (Ollama). It may end the request with an error instead,
    # without a token count. The agent asks again, with room (#125).
    drops_cut_off_calls = False

    def __init__(
        self,
        base_url: str,
        timeout: float = 600.0,
        transport: httpx.BaseTransport | None = None,
        debug_log: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout  # seconds to wait while the server sends nothing
        self.debug_log = debug_log
        self.clock = clock  # for Completion.timing; tests give a fake one
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=5.0),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- server info ---------------------------------------------------------

    def health(self) -> dict[str, Any]:
        """The server's status, with its ``version``; fails if it is not this server."""
        raise NotImplementedError

    def list_models(self) -> list[dict[str, Any]]:
        """Downloaded models, each with an ``id`` and optionally ``recipe`` and ``labels``."""
        raise NotImplementedError

    def model_info(self, model: str) -> dict[str, Any]:
        """Details of one model; ``context_length`` is the window Hearth gets."""
        raise NotImplementedError

    def loaded_models(self) -> list[str]:
        """The models in memory now."""
        raise NotImplementedError

    def loaded_window(self, model: str) -> int:
        """The context window model is loaded with, or 0 when it is not loaded."""
        raise NotImplementedError

    def set_window(self, model: str) -> int:
        """The context window the user set in the server for model, or 0."""
        return 0

    def memory_split(self, model: str) -> tuple[int, int] | None:
        """Bytes the loaded model takes in all and in video memory, or None
        when it is not loaded or the server does not say."""
        return None

    def load(self, model: str, ctx_size: int) -> None:
        """Load model with a context window of ctx_size tokens."""
        raise NotImplementedError

    def loaded_as_hearth_loads(self, model: str) -> bool:
        """Whether model, if loaded, has the load options Hearth asks for
        besides its window; False means load it again. True unless known
        otherwise, and when it is not loaded."""
        return True

    def prompt_limit(self, model: str) -> int | None:
        """The most tokens of a prompt the server reads for model, keeping
        the end of a longer one; None when it reads all that fits in the
        window."""
        return None

    def unload(self) -> None:
        """Unload every model, so the next load has the most memory to work with."""
        raise NotImplementedError

    def pull_command(self, model: str) -> str:
        """The command that downloads model."""
        raise NotImplementedError

    def _request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> httpx.Response:
        # A path can hold a model's name, as the user typed it (#395).
        path = encode_text(path).decode()
        try:
            response = self._http.request(method, path, **json_body(body))
        except httpx.HTTPError as exc:
            raise ServerError(
                f"Cannot reach {self.name} at {self.base_url}: {self._why(exc)}"
            ) from exc
        if response.status_code >= 400:
            error = ServerError(
                _error_message(response.status_code, response.text, self.name)
            )
            error.status = response.status_code
            raise error
        return response

    def _why(self, exc: httpx.HTTPError) -> str:
        """Why a request failed. One that timed out says after how long, and
        names the setting; connecting has a limit of its own, without one."""
        if not isinstance(exc, httpx.TimeoutException) or isinstance(
            exc, httpx.ConnectTimeout
        ):
            return str(exc)
        return (
            f"timed out after {self.timeout:g} seconds with nothing from the "
            "server. To wait longer, set HEARTH_REQUEST_TIMEOUT to more seconds."
        )

    def _post(self, path: str, body: dict[str, Any]) -> None:
        self._request("POST", path, body)

    def _get_json(self, path: str) -> dict[str, Any]:
        return self._json(path, self._request("GET", path))

    def _post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return self._json(path, self._request("POST", path, body))

    def _json(self, path: str, response: httpx.Response) -> dict[str, Any]:
        try:
            result = response.json()
        except ValueError as exc:
            raise ServerError(
                f"{self.base_url}{path} did not answer with JSON; is something other "
                f"than {self.name} using that port?"
            ) from exc
        if not isinstance(result, dict):
            raise ServerError(f"{self.base_url}{path} gave an unexpected answer")
        return result

    # -- chat ----------------------------------------------------------------

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
        on_text: TextCallback | None = None,
        on_reasoning: TextCallback | None = None,
        repair_final_chunk: bool = False,
        options: dict[str, Any] | None = None,
        on_event: EventCallback | None = None,
    ) -> Completion:
        """Stream one completion, calling on_text with visible text as it arrives.

        options holds more request fields, such as ``top_p`` or ``stop``, and
        ``enable_thinking``. on_event is called as each chunk arrives; an
        exception it raises stops the reply, and closing the stream stops the
        server generating.
        """
        options = options or {}
        path, body = self._chat_request(
            messages, model, tools, max_tokens, temperature, options
        )
        if self.debug_log:
            self._debug(">>> REQUEST", json.dumps(short_data(body), indent=1))
        first_token: list[float] = []
        try:
            start = self.clock()
            with self._http.stream("POST", path, **json_body(body)) as response:
                if response.status_code >= 400:
                    response.read()
                    raise ServerError(
                        _error_message(response.status_code, response.text, self.name)
                    )
                lines = self._debug_lines(response.iter_lines())
                completion = _collect_stream(
                    _note_first_token(
                        self._chat_events(model, lines, on_event),
                        self.clock,
                        first_token,
                    ),
                    on_text,
                    on_reasoning,
                    repair_final_chunk,
                    tools=tools,
                    server=self.name,
                    max_tokens=max_tokens,
                    **self._stream_traits(model, tools, options),
                )
        except httpx.HTTPError as exc:
            raise ServerError(
                f"Lost connection to {self.name}: {self._why(exc)}"
            ) from exc
        if first_token:
            completion.timing = Timing(
                first_token=first_token[0] - start,
                decoding=self.clock() - first_token[0],
            )
        return completion

    def _chat_request(
        self,
        messages: list[dict[str, Any]],
        model: str,
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
        options: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """The path to post a chat to, and the body to post."""
        raise NotImplementedError

    def _chat_events(
        self, model: str, lines: Iterator[str], on_event: EventCallback | None
    ) -> Iterator[dict[str, Any]]:
        """The model's streamed reply as OpenAI-style chunks."""
        raise NotImplementedError

    def _stream_traits(
        self,
        model: str,
        tools: list[dict[str, Any]] | None,
        options: dict[str, Any],
    ) -> dict[str, bool]:
        """How to read this model's stream: ``harmony`` and ``thinks_first``."""
        return {"harmony": False, "thinks_first": False}

    def _debug(self, *parts: str) -> None:
        if self.debug_log:
            with self.debug_log.open(
                "a", encoding="utf-8", errors="backslashreplace"
            ) as handle:
                handle.write("\n".join(parts) + "\n")

    def _debug_lines(self, lines: Iterator[str]) -> Iterator[str]:
        """Pass lines through, copying them to the debug log when there is one."""
        if self.debug_log:
            self._debug("<<< RESPONSE")
        for line in lines:
            if line and self.debug_log:
                self._debug(line)
            yield line


# The recipe of Lemonade's NPU models, which its NPU server, ryzenai-server,
# runs. That server keeps only the end of a long prompt (#380): as many tokens
# as the model's folder sets, or NPU_PROMPT_LIMIT where it sets none. These
# limits were measured with ryzenai-server 1.9.0 (Lemonade 2026.49.0), for
# when the server can't be asked.
NPU_RECIPE = "ryzenai-llm"
NPU_PROMPT_LIMITS = {"Qwen3.5-4B-NPU": 4096, "Qwen3-4B-Instruct-2507-NPU": 4096}
NPU_PROMPT_LIMIT = 2048  # as for Phi-4-NPU and gpt-oss-20b-NPU
# Seconds to wait for the NPU server's /health, which answers at once.
BACKEND_TIMEOUT = 2.0


class LemonadeClient(ChatClient):
    """Lemonade Server's OpenAI-compatible API, as its NPU backend serves it."""

    name = "Lemonade"
    backend = "lemonade"
    default_model = "Qwen3.5-4B-NPU"
    # Where Hearth writes its copies of GGUF models' chat templates
    # (chat_templates.py); None makes none.
    template_dir: Path | None = None

    def __init__(
        self,
        base_url: str,
        timeout: float = 600.0,
        transport: httpx.BaseTransport | None = None,
        debug_log: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(base_url, timeout, transport, debug_log, clock)
        # By model, once each: /models/{model}/options, and Hearth's copy of
        # the chat template or None.
        self._options: dict[str, dict[str, Any]] = {}
        self._templates: dict[str, Path | None] = {}
        # By model, once it is known: its prompt limit, or None (prompt_limit).
        self._prompt_limits: dict[str, int | None] = {}

    def health(self) -> dict[str, Any]:
        return self._get_json("/health")

    def list_models(self) -> list[dict[str, Any]]:
        data = self._get_json("/models").get("data")
        return (
            [m for m in data if isinstance(m, dict)] if isinstance(data, list) else []
        )

    def model_info(self, model: str) -> dict[str, Any]:
        return self._get_json(f"/models/{model}")

    def loaded_models(self) -> list[str]:
        return [
            str(m.get("model_name"))
            for m in self.health().get("all_models_loaded") or []
            if isinstance(m, dict)
        ]

    def loaded_window(self, model: str) -> int:
        if (loaded := self._loaded(model)) is None:
            return 0
        # An automatic window shows here as the number Lemonade chose.
        size = (loaded.get("recipe_options") or {}).get("ctx_size")
        return size if isinstance(size, int) and size > 0 else 0

    def set_window(self, model: str) -> int:
        """``ctx_size`` as `lemonade config set` keeps it; -1 is Lemonade's own
        choice."""
        size = (self._model_options(model).get("effective") or {}).get("ctx_size")
        return size if isinstance(size, int) and size > 0 else 0

    def _loaded(self, model: str) -> dict[str, Any] | None:
        """model's entry among the loaded models in /health, or None."""
        for loaded in self.health().get("all_models_loaded") or []:
            if isinstance(loaded, dict) and loaded.get("model_name") == model:
                return loaded
        return None

    def prompt_limit(self, model: str) -> int | None:
        """The NPU server keeps only the last max_prompt_length tokens of a
        prompt, and says nothing (#380). This is that limit as the server
        gives it, or where it can't be asked, the one measured for the model,
        or else the server's default. None for a model of another recipe, and
        when Lemonade can't say which recipe it is.

        Known once for a loaded model, it is not asked again. Of an NPU model
        not loaded yet, it is asked again next time, as only a loaded model's
        server can say."""
        if model in self._prompt_limits:
            return self._prompt_limits[model]
        try:
            loaded = self._loaded(model)
            recipe = (loaded or {}).get("recipe") or self.model_info(model).get(
                "recipe"
            )
        except ServerError:
            return None
        if recipe != NPU_RECIPE:
            limit = None
        elif loaded is None:
            return NPU_PROMPT_LIMITS.get(model, NPU_PROMPT_LIMIT)
        else:
            limit = self._served_limit(loaded) or NPU_PROMPT_LIMITS.get(
                model, NPU_PROMPT_LIMIT
            )
        self._prompt_limits[model] = limit
        return limit

    def _served_limit(self, loaded: dict[str, Any]) -> int | None:
        """max_prompt_length from the /health of the loaded model's own server,
        or None. That server listens only on Lemonade's computer, on
        127.0.0.1, so it is asked only when Lemonade runs on this one."""
        url = loaded.get("backend_url")
        if not isinstance(url, str) or not self._on_this_computer():
            return None
        try:
            parts = urlsplit(url)
            response = self._http.get(
                f"{parts.scheme}://{parts.netloc}/health", timeout=BACKEND_TIMEOUT
            )
            value = response.json().get("max_prompt_length")
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, AttributeError):
            return None  # an address it can't be asked at, or an odd answer
        return value if isinstance(value, int) and value > 0 else None

    def _on_this_computer(self) -> bool:
        return urlsplit(self.base_url).hostname in ("localhost", "127.0.0.1", "::1")

    def load(self, model: str, ctx_size: int) -> None:
        """Load model with a context window of ctx_size tokens.

        Lemonade does nothing if the model is already loaded with those
        options, and loads it again if they differ. Recipes that take no
        window ignore ctx_size; the NPU models' recipe, ryzenai-llm, takes it.

        A GGUF model Hearth has a copy of the chat template for is loaded with
        it: Lemonade's own arguments for the model, which a load's arguments
        replace, and ``--chat-template-file``. If Lemonade refuses that load
        and one without the copy works, the copy is not tried again until its
        :func:`~hearth.chat_templates.failed_mark` is deleted. A load that got
        no answer, such as one that timed out, fails as any load does.
        """
        body: dict[str, Any] = {"model_name": model, "ctx_size": ctx_size}
        if (args := self._template_args(model)) is None:
            self._post("/load", body)
            return
        try:
            self._post("/load", {**body, "llamacpp_args": args})
            return
        except ServerError as exc:
            if exc.status is None:  # no answer, as on a timeout: not the copy's
                raise
            failure = exc
        self._post("/load", body)  # failing too, it is not the copy's fault
        self._debug(f"loading {model} with Hearth's chat template failed: {failure}")
        if (copy := self._templates.get(model)) is not None:
            try:
                chat_templates.failed_mark(copy).write_text(
                    f"{model}: {failure}\n", encoding="utf-8"
                )
            except OSError:
                pass  # tried again next run
        self._templates[model] = None

    def loaded_as_hearth_loads(self, model: str) -> bool:
        """False when model is loaded without the chat template Hearth has a
        copy for, as when something else loaded it. Loaded with a template
        someone chose, it is theirs and stays."""
        if (copy := self._template(model)) is None:
            return True
        for loaded in self.health().get("all_models_loaded") or []:
            if isinstance(loaded, dict) and loaded.get("model_name") == model:
                args = (loaded.get("recipe_options") or {}).get("llamacpp_args")
                if not isinstance(args, str):
                    return False
                return copy.as_posix() in args or bool(CHOSEN_TEMPLATE.search(args))
        return True

    def _model_options(self, model: str) -> dict[str, Any]:
        """The options a load of model would use, by layer
        (``/models/{model}/options``); {} from a Lemonade without them. Any
        other error is raised, and asked again next time."""
        if model not in self._options:
            try:
                self._options[model] = self._get_json(f"/models/{model}/options")
            except ServerError as exc:
                if exc.status != 404:
                    raise
                self._options[model] = {}
        return self._options[model]

    def _template_args(self, model: str) -> str | None:
        """The llamacpp_args that load model with Hearth's copy of its chat
        template, or None when it gets none."""
        if (copy := self._template(model)) is None:
            return None
        args = self._model_options(model)["effective"]["llamacpp_args"]
        path = copy.as_posix()
        if re.search(r"\s", path):
            path = f"'{path}'"
        return f"{args} --chat-template-file {path}".strip()

    def _template(self, model: str) -> Path | None:
        """Hearth's copy of model's chat template, written once, or None.

        When Lemonade can't answer, there is none this time, and it is asked
        again next time."""
        if model not in self._templates:
            try:
                self._templates[model] = self._write_template(model)
            except ServerError as exc:
                self._debug(f"no copy of {model}'s chat template yet: {exc}")
                return None
            except OSError as exc:
                self._debug(f"no copy of {model}'s chat template: {exc}")
                self._templates[model] = None
        return self._templates[model]

    def _write_template(self, model: str) -> Path | None:
        # llama-server reads the copy from this machine's disk.
        local = self._on_this_computer()
        if self.template_dir is None or not local or "'" in str(self.template_dir):
            return None
        info = self.model_info(model)
        # Of a model not downloaded, Lemonade's arguments lack those it gives
        # the model's architecture, which a load with the copy would drop.
        if info.get("recipe") != "llamacpp" or info.get("downloaded") is not True:
            return None
        args = (self._model_options(model).get("effective") or {}).get("llamacpp_args")
        # Without the model's own arguments a load would drop them; and a
        # template someone chose is theirs (--chat-template-kwargs is not one).
        if not isinstance(args, str) or CHOSEN_TEMPLATE.search(args):
            return None
        checkpoint = (info.get("checkpoints") or {}).get("main") or info.get(
            "checkpoint"
        )
        if not isinstance(checkpoint, str):
            return None
        gguf = chat_templates.checkpoint_file(checkpoint, chat_templates.hub_folder())
        stock = chat_templates.gguf_chat_template(gguf) if gguf else None
        copy = chat_templates.keep_empty_thinking(stock) if stock else None
        if copy is None:
            return None
        path = chat_templates.write_copy(copy, self.template_dir)
        return None if chat_templates.failed_mark(path).exists() else path

    def unload(self) -> None:
        self._post("/unload", {})

    def pull_command(self, model: str) -> str:
        return f"lemonade pull {model}"

    def _chat_request(
        self,
        messages: list[dict[str, Any]],
        model: str,
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
        options: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        thinking = options.get("enable_thinking", options.get("thinking"))
        # Only with Hearth's template does the switch keep the cache, and it
        # was measured only there (#349).
        if thinking is False and self._template(model) is not None:
            options = thinking_off_by_template(options)
        body: dict[str, Any] = {
            **options,
            "model": model,
            # The NPU server drops tool calls from earlier assistant messages,
            # which gpt-oss's chat template rejects. Flattened, the calls are
            # text, which llama-server does not read as JSON (#312).
            "messages": (
                flatten_tool_history(messages)
                if is_harmony_model(model)
                else lemonade_messages(messages)
            ),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if tools:
            body["tools"] = tools
        return "/chat/completions", body

    def _chat_events(
        self, model: str, lines: Iterator[str], on_event: EventCallback | None
    ) -> Iterator[dict[str, Any]]:
        return _sse_events(lines, on_event)

    def _stream_traits(
        self,
        model: str,
        tools: list[dict[str, Any]] | None,
        options: dict[str, Any],
    ) -> dict[str, bool]:
        # Lemonade turns thinking off with enable_thinking, or thinking, false.
        # Given tools, Qwen3.5 on the NPU thinks all the same, only for less
        # long, and still ends its thinking with </think>.
        thinking = options.get("enable_thinking", options.get("thinking"))
        return {
            "harmony": is_harmony_model(model),
            "thinks_first": thinks_first(model)
            and (thinking is not False or bool(tools)),
        }


# Request fields that go in an Ollama chat's "options", under the same name.
OLLAMA_OPTIONS = (
    "stop",
    "top_p",
    "top_k",
    "seed",
    "repeat_penalty",
    "frequency_penalty",
    "presence_penalty",
)


# The fewest tokens of a reply whose speed is kept (#402). A short pause, or a
# token more or less, changes the speed of a few tokens a lot. In 50, one token
# is 2%, well within what WRITING_SHARE leaves.
LEAST_MEASURED = 50
# The share of a request's time that Hearth counts on for writing, at the speed
# of an earlier reply. The rest is for a speed that falls as the context grows,
# and for a prompt that has to be read again. On the GPU, bonsai-2:27b wrote
# about 62 tokens a second in a reply of 2,368 tokens and 56 in one of 33,804
# (#125). A model partly on the CPU may lose more.
WRITING_SHARE = 0.8
# With a model in memory already, Ollama gives a small part of a second as the
# time it took to load. This many seconds mean that it was loaded again.
LOADED_AGAIN = 1.0


class OllamaClient(ChatClient):
    """Ollama's own API, which runs models on a GPU (or the CPU).

    Ollama's OpenAI-compatible endpoint cannot set the context window: a
    request there loads the model again with the server's default (4,096
    tokens on a 16 GB card), whatever window it was loaded with. Its own
    ``/api/chat`` takes ``num_ctx`` with every request, so this client sends
    Hearth's window each time and the model is loaded once, with that window.
    Thinking comes apart from the answer and tool calls come whole, so none of
    the NPU stream's repairs are needed.

    A call cut off at the token limit does not come at all. Ollama either
    drops it, and the reply ends with ``done_reason: "length"`` and no call,
    or ends the request with an error (see :func:`unparsed_call`). The agent
    asks for both again with room for the whole call, and answers the reply as
    a cut-off call if that does not bring it. Two more errors end a reply
    without naming the call it held (see :func:`aborted_reply`).
    """

    name = "Ollama"
    backend = "ollama"
    # Best of the models tried on an RTX 4080 SUPER (16 GB); see the wiki's
    # Running-on-a-GPU page.
    default_model = "bonsai-2:27b"
    # Settings' 16,000 limits waiting on the NPU, which reads 400 tokens a
    # second. The GPU reads 4,000 to 14,000, and at 16,000 the benchmark's
    # long tasks failed; at 32,000 they passed, and bonsai-2:27b took 542 s
    # for the 24 tasks three times against 841 s (#111). 60,000 did no better.
    default_context_budget = 32000
    # With a file's older pages replaced once they pass 8,000 characters,
    # which is any two whole pages, bonsai-2:27b never had more than one page
    # of a long file in front of it. It read reports.py, and atom.py with
    # legacy_atom.py, again and again until it was stopped: long-report-doc
    # and long-compare fell from 2 of 2 to 0 of 2, and the largest prompt from
    # about 25,000 tokens to 9,400 (#203). The 32,000 budget has room for the
    # files whole, and these models answer from them.
    replaces_older_pages = False
    # bonsai-2:27b's long write_file came back as an empty reply that ended at
    # the limit, with nothing of the call (#125).
    drops_cut_off_calls = True

    def __init__(
        self,
        base_url: str,
        timeout: float = 600.0,
        transport: httpx.BaseTransport | None = None,
        debug_log: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
        num_ctx: int | None = None,
        keep_alive: str | int | None = None,
    ) -> None:
        # The native API is at the root: http://host:11434/api/chat.
        base_url = base_url.rstrip("/")
        for suffix in ("/v1", "/api"):
            base_url = base_url.removesuffix(suffix)
        super().__init__(base_url, timeout, transport, debug_log, clock)
        # The window every request asks for; None leaves it to Ollama.
        self.num_ctx = num_ctx
        # How long the model stays loaded after each request; None leaves it
        # to Ollama (5 minutes).
        self.keep_alive = keep_alive
        # By model, from its last reply of LEAST_MEASURED tokens or more: the
        # seconds it took to read the prompt, and the tokens a second it wrote.
        self._speeds: dict[str, tuple[float, float]] = {}

    def health(self) -> dict[str, Any]:
        info = self._get_json("/api/version")
        if not isinstance(info.get("version"), str):
            raise ServerError(f"{self.base_url}/api/version gave an unexpected answer")
        return info

    def list_models(self) -> list[dict[str, Any]]:
        data = self._get_json("/api/tags").get("models")
        models = []
        for model in data if isinstance(data, list) else []:
            if not isinstance(model, dict) or not model.get("name"):
                continue
            details = model.get("details") or {}
            size = " ".join(
                str(details[key])
                for key in ("parameter_size", "quantization_level")
                if details.get(key)
            )
            models.append(
                {
                    "id": model["name"],
                    "object": "model",
                    "owned_by": "ollama",
                    "recipe": size,
                    "labels": list(model.get("capabilities") or []),
                }
            )
        return models

    def model_info(self, model: str) -> dict[str, Any]:
        """The model's details, with the window Hearth's requests get.

        That is the window asked for, or the model's own limit when it is
        smaller.
        """
        info = self._post_json("/api/show", {"model": model})
        limit = next(
            (
                value
                for key, value in (info.get("model_info") or {}).items()
                if key.endswith(".context_length") and isinstance(value, int)
            ),
            0,
        )
        window = min(self.num_ctx, limit) if self.num_ctx and limit else limit
        return {**info, "context_length": window or self.num_ctx or 0}

    def _running(self) -> list[dict[str, Any]]:
        models = self._get_json("/api/ps").get("models")
        return [m for m in models if isinstance(m, dict)] if models else []

    def loaded_models(self) -> list[str]:
        return [str(m.get("name")) for m in self._running()]

    def loaded_window(self, model: str) -> int:
        for loaded in self._running():
            if loaded.get("name") == model or loaded.get("model") == model:
                size = loaded.get("context_length")
                return size if isinstance(size, int) and size > 0 else 0
        return 0

    def memory_split(self, model: str) -> tuple[int, int] | None:
        """From /api/ps: ``size``, and ``size_vram``, the part on the GPU.

        When the model and its window do not fit in video memory, Ollama runs
        the rest on the CPU without saying so (#109).
        """
        for loaded in self._running():
            if loaded.get("name") == model or loaded.get("model") == model:
                size, vram = loaded.get("size"), loaded.get("size_vram")
                if isinstance(size, int) and isinstance(vram, int) and size > 0:
                    return size, vram
        return None

    def load(self, model: str, ctx_size: int) -> None:
        """Load model with a context window of ctx_size tokens.

        Later requests ask for the same window, so the model stays loaded.
        """
        self.num_ctx = ctx_size
        # With another window, or after another model, more or less of a model
        # can be on the CPU: no speed from before holds.
        self._speeds.clear()
        body: dict[str, Any] = {"model": model, "options": {"num_ctx": ctx_size}}
        if self.keep_alive is not None:
            body["keep_alive"] = self.keep_alive
        self._post("/api/generate", body)

    def unload(self) -> None:
        for model in self.loaded_models():
            self._post("/api/generate", {"model": model, "keep_alive": 0})

    def pull_command(self, model: str) -> str:
        return f"ollama pull {model}"

    def _chat_request(
        self,
        messages: list[dict[str, Any]],
        model: str,
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
        options: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        settings: dict[str, Any] = {
            key: options[key] for key in OLLAMA_OPTIONS if options.get(key) is not None
        }
        if isinstance(settings.get("stop"), str):
            # Chat Completions takes one stop string or a list; Ollama a list.
            settings["stop"] = [settings["stop"]]
        settings.update(temperature=temperature, num_predict=max_tokens)
        if self.num_ctx:
            settings["num_ctx"] = self.num_ctx
        body: dict[str, Any] = {
            "model": model,
            "messages": ollama_messages(messages),
            "stream": True,
            "options": settings,
        }
        if tools:
            body["tools"] = tools
        if self.keep_alive is not None:
            body["keep_alive"] = self.keep_alive
        if options.get("enable_thinking", options.get("thinking")) is False:
            # gpt-oss always thinks and takes a level instead of true or false.
            body["think"] = "low" if is_harmony_model(model) else False
        if fmt := ollama_format(options.get("response_format")):
            body["format"] = fmt
        return "/api/chat", body

    def _chat_events(
        self, model: str, lines: Iterator[str], on_event: EventCallback | None
    ) -> Iterator[dict[str, Any]]:
        return _ollama_events(lines, on_event, lambda end: self._note_speed(model, end))

    def _note_speed(self, model: str, end: dict[str, Any]) -> None:
        """Keep how fast model wrote a reply, from the line that ends it."""
        tokens = int(end.get("eval_count") or 0)
        writing = _seconds(end.get("eval_duration"))
        reading = _seconds(end.get("prompt_eval_duration"))
        if _seconds(end.get("load_duration")) >= LOADED_AGAIN:
            # As in load: no speed from before holds.
            self._speeds.pop(model, None)
        if tokens >= LEAST_MEASURED and writing > 0:
            self._speeds[model] = reading, tokens / writing

    def writable_in_time(self, model: str) -> int | None:
        """About how many tokens model can write before a request times out, or
        None when no reply since the last load has shown its speed.

        Ollama sends nothing of a tool call until the call is whole, so all of
        it has to be written within the timeout. This is for a request that
        sends the last prompt again: Ollama has most of it in its cache, so
        the time it took to read counts only where WRITING_SHARE leaves less.
        """
        if (measured := self._speeds.get(model)) is None:
            return None
        reading, speed = measured
        writing = min(self.timeout * WRITING_SHARE, self.timeout - reading)
        return max(0, int(writing * speed))


def _seconds(nanoseconds: Any) -> float:
    """One of the times Ollama gives with a reply, or 0 for none. Another server
    with this API may send something else, and by then the reply is there."""
    try:
        seconds = float(nanoseconds or 0) / 1e9
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return seconds if math.isfinite(seconds) else 0.0


_UNPARSED_CALL = re.compile(
    r"error parsing tool call: raw='(?P<raw>.*?)(?:', err=(?P<err>.*))?$", re.DOTALL
)
_JSON_KEY = re.compile(r'"([A-Za-z_]\w*)"\s*:')
# As Ollama sent it for ornith-1.5:9b when a write_file call stopped at the
# token limit, in runs for #125: the tool's name and the reason, without the
# call's text.
_INVALID_ARGUMENTS = re.compile(
    r'invalid tool call arguments for "(?P<name>[^"]+)": (?P<err>.*)$', re.DOTALL
)
# What Go's JSON reader says of text that stops in the middle.
_ENDS_EARLY = ("unexpected end of JSON input", "unexpected EOF")


def unparsed_call(
    error: str, tools: Sequence[dict[str, Any]] | None
) -> ToolCall | None:
    """The call in Ollama's "error parsing tool call" error, or None.

    Ollama reads tool calls itself, and when a model writes one that is not
    valid JSON it ends the request with this error instead of the call.
    Hearth's agent takes the call back from it, as one that did not parse,
    and asks for it again, unless :func:`load_json` can put it right;
    ``hearth serve`` passes the error on, since an editor would run whatever
    call it was given.

    The error gives the call's text but not its tool. The tool is the one
    whose parameters include every key in the text, needing the fewest it
    does not have; with no such tool, there is no call.

    Its other error, "invalid tool call arguments", names the tool and gives
    only the reason. Either way, arguments that stop in the middle are a call
    cut off at the token limit: Ollama sends no token count with an error, so
    the reason is what shows the cut. Such a call is marked ``cut_off``, and
    the model is told to send less, not the same call again.
    """
    if not tools:
        return None
    if named := _INVALID_ARGUMENTS.search(error):
        reason = named["err"].strip() or "they are not valid JSON"
        call = ToolCall(
            id=new_call_id(),
            name=named["name"],
            arguments={},
            parse_error=f"the arguments could not be read ({reason})",
        )
        if _ends_early(reason):
            _mark_cut_off(call)
        return call
    match = _UNPARSED_CALL.search(error)
    if not match:
        return None
    raw = match["raw"]
    # Without its reason, the error was cut short, and the call with it.
    arguments, _, note = parse_arguments(raw, repair=bool(match["err"]))
    keys = set(arguments) if note else set(_JSON_KEY.findall(raw))
    best: tuple[int, str] | None = None
    for tool in tools:
        function = tool.get("function") or {}
        schema = function.get("parameters") or {}
        properties = set(schema.get("properties") or {})
        required = set(schema.get("required") or [])
        if not keys or not keys <= properties:
            continue
        missing = len(required - keys)
        if best is None or missing < best[0]:
            best = (missing, str(function.get("name", "")))
    if best is None or not best[1]:
        return None
    if note:  # a slip load_json put right, so the call runs
        return ToolCall(
            id=new_call_id(),
            name=best[1],
            arguments=arguments,
            raw_arguments=json.dumps(arguments),
            note=note,
        )
    reason = (match["err"] or "").strip() or "it is not valid JSON"
    call = ToolCall(
        id=new_call_id(),
        name=best[1],
        arguments={},
        raw_arguments=raw,
        parse_error=f"the arguments could not be read ({reason})",
    )
    if _ends_early(reason):
        _mark_cut_off(call)
    return call


def _ends_early(reason: str) -> bool:
    """Whether Ollama's reason says the arguments stopped in the middle."""
    return any(reason.startswith(end) for end in _ENDS_EARLY)


# As Ollama 0.40.19 sent them for bonsai-2:27b's long write_file calls, in GPU
# runs for #125. The whole message has to match: other text around these words
# is another error, such as one that quotes a call's text.
_ABORTED = re.compile(
    r"Ollama (?:returned HTTP \d+|error): (?:"
    r"(?P<looped>prediction aborted, token repeat limit reached)"
    r"|XML syntax error on line \d+: unexpected EOF)"
)


def aborted_reply(error: str) -> Completion | None:
    """The reply behind an error of Ollama's that names no call, or None.

    error is a :class:`ServerError`'s text. Ollama ends a reply this way

    - when one token, or blank ones, came more than 100 times in a row, in a
      call or in text. The reply ends as :data:`REPETITION`, as one that
      Hearth finds looping does.
    - when a call written as XML-style tags, as Qwen3.5's models write them,
      stops in the middle. The reply ends as ``length``, as a cut-off call
      does. Ollama's parser reads such a call at its ``</tool_call>``, so the
      model closed it too early itself: at the token limit the call is dropped
      instead. The one in the runs came after 13,395 tokens of 16,384.

    Neither is asked for again: more room would repeat the first for longer,
    and bring the second again as it was.

    Neither says which tool was called, so there is no call to give back, as
    :func:`unparsed_call` does. ``hearth serve`` passes both errors on.
    """
    match = _ABORTED.fullmatch(error)
    if not match:
        return None
    reason = REPETITION if match["looped"] else "length"
    return Completion(content="", finish_reason=reason, aborted=True)


# llama-server's flags that pick a chat template, in llamacpp_args.
CHOSEN_TEMPLATE = re.compile(r"(?:^|\s)--chat-template(?:-file)?(?:[\s=]|$)")


def thinking_off_by_template(options: dict[str, Any]) -> dict[str, Any]:
    """options with thinking turned off by the chat template's own
    ``enable_thinking``, in ``chat_template_kwargs``, in place of Lemonade's.

    For a llama.cpp model, Lemonade's ``enable_thinking: false`` changes the
    request around the last user message, so each new user message read the
    turn again on Qwen3.5-9B-GGUF: 4,245 tokens and 21 s for a follow-up, and
    97 tokens and 1.2 s this way with Hearth's copy of the template (#349).
    Hearth sends it only with that copy: the stock template rewrites the turn
    either way, and the NPU models ignore ``chat_template_kwargs``.
    """
    kept = {
        k: v for k, v in options.items() if k not in ("enable_thinking", "thinking")
    }
    given = kept.get("chat_template_kwargs")
    kept["chat_template_kwargs"] = {
        **(given if isinstance(given, dict) else {}),
        "enable_thinking": False,
    }
    return kept


def lemonade_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages with each tool call's arguments as a JSON object (#312).

    llama-server, which runs Lemonade's GGUF models, reads the arguments of
    every call in the conversation as JSON, for chat templates such as
    Qwen3.5's that write them only when they are an object, and refuses the
    whole request at arguments it cannot read. A cut-off call is kept in the
    conversation as it was cut, so arguments that are not an object go as
    the object :func:`parse_arguments` reads from them, as on Ollama: ``{}``
    for a cut-off call, whose result already says it was not run. Arguments
    that are an object go as they were written, so that llama.cpp's prompt
    cache still matches. The messages given are not changed.
    """
    out: list[dict[str, Any]] = []
    for message in messages:
        if calls := message.get("tool_calls"):
            converted = []
            for call in calls:
                function = call.get("function") or {}
                arguments = function.get("arguments")
                if isinstance(arguments, str) and not _is_json_object(arguments):
                    object_text = json.dumps(parse_arguments(arguments)[0])
                    call = {**call, "function": {**function, "arguments": object_text}}
                converted.append(call)
            message = {**message, "tool_calls": converted}
        out.append(message)
    return out


def _is_json_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except json.JSONDecodeError:
        return False


def ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chat Completions messages in the form Ollama's own API takes.

    A tool call's arguments are an object, not JSON text; a tool result names
    its tool; and text given in parts is one string, with any images beside it.
    """
    names: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for message in messages:
        message = dict(message)
        if calls := message.get("tool_calls"):
            converted = []
            for call in calls:
                function = dict(call.get("function") or {})
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = parse_arguments(function["arguments"])[0]
                names[str(call.get("id"))] = str(function.get("name", ""))
                converted.append({**call, "function": function})
            message["tool_calls"] = converted
        if message.get("role") == "tool" and "tool_name" not in message:
            if name := names.get(str(message.get("tool_call_id"))):
                message["tool_name"] = name
        content = message.get("content")
        if isinstance(content, list):
            texts, images = [], []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    texts.append(str(part.get("text", "")))
                elif part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    if isinstance(url, str) and "base64," in url:
                        images.append(url.split("base64,", 1)[1])
            message["content"] = "\n".join(texts)
            if images:
                message["images"] = images
        elif content is None:
            message["content"] = ""
        out.append(message)
    return out


def ollama_format(response_format: Any) -> str | dict[str, Any] | None:
    """Chat Completions' response_format as Ollama's format: "json" or a schema."""
    if not isinstance(response_format, dict):
        return None
    if response_format.get("type") == "json_object":
        return "json"
    if response_format.get("type") == "json_schema":
        schema = (response_format.get("json_schema") or {}).get("schema")
        return schema if isinstance(schema, dict) else "json"
    return None


def _ollama_events(
    lines: Iterator[str],
    on_event: EventCallback | None = None,
    on_end: Callable[[dict[str, Any]], None] | None = None,
) -> Iterator[dict[str, Any]]:
    """Ollama's stream of JSON lines as OpenAI-style chunks.

    Each tool call comes whole in one line, so each gets the next index; the
    line that ends the reply has the token counts and times, and goes to on_end.
    """
    calls = 0
    for line in lines:
        if not line.strip():
            continue
        if on_event:
            on_event()
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if "error" in event:
            yield {"error": event["error"]}
            return
        message = event.get("message") or {}
        delta: dict[str, Any] = {}
        if message.get("content"):
            delta["content"] = message["content"]
        if message.get("thinking"):
            delta["reasoning_content"] = message["thinking"]
        tool_calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments", {})
            tool_calls.append(
                {
                    "index": calls,
                    "id": call.get("id") or "",
                    "type": "function",
                    "function": {
                        "name": function.get("name", ""),
                        "arguments": (
                            arguments
                            if isinstance(arguments, str)
                            else json.dumps(arguments)
                        ),
                    },
                }
            )
            calls += 1
        if tool_calls:
            delta["tool_calls"] = tool_calls
        done = bool(event.get("done"))
        chunk: dict[str, Any] = {
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": (
                        ("length" if event.get("done_reason") == "length" else "stop")
                        if done
                        else None
                    ),
                }
            ]
        }
        if done:
            chunk["usage"] = {
                "prompt_tokens": int(event.get("prompt_eval_count") or 0),
                "completion_tokens": int(event.get("eval_count") or 0),
            }
            if on_end:
                on_end(event)
        yield chunk
        if done:
            return


def _sse_events(
    lines: Iterator[str], on_event: EventCallback | None = None
) -> Iterator[dict[str, Any]]:
    for line in lines:
        if not line.startswith("data:"):
            continue
        if on_event:
            on_event()
        payload = line[5:].strip()
        if payload == "[DONE]":
            return
        if not payload:
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            yield event


def _note_first_token(
    events: Iterator[dict[str, Any]], clock: Callable[[], float], noted: list[float]
) -> Iterator[dict[str, Any]]:
    """Pass events through, appending to noted the time the first token came.

    The first chunk can carry only the role, so the first token is the first
    chunk with text, thinking or a tool call in it.
    """
    for event in events:
        if not noted and any(
            (choice.get("delta") or {}).get(key)
            for choice in event.get("choices") or []
            for key in ("content", "reasoning_content", "tool_calls")
        ):
            noted.append(clock())
        yield event


def _collect_stream(
    events: Iterator[dict[str, Any]],
    on_text: TextCallback | None,
    on_reasoning: TextCallback | None,
    repair_final_chunk: bool = False,
    harmony: bool = False,
    thinks_first: bool = False,
    tools: Sequence[dict[str, Any]] | None = None,
    server: str = "Lemonade",
    max_tokens: int | None = None,
) -> Completion:
    content: list[str] = []
    reasoning: list[str] = []
    partial_calls: dict[int, dict[str, str]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    text_filter: ToolCallTextFilter | HarmonyTextFilter | None = None
    thinking_filter: ThinkingFilter | None = None
    checked = {"content": 0, "reasoning": 0}

    def show(thinking: str, answer: str) -> None:
        if thinking and on_reasoning:
            on_reasoning(thinking)
        if answer and on_text:
            on_text(answer)

    def feed(text: str) -> None:
        """Show what can be shown now: the thinking, and the answer without its
        tool calls. Split first, as thinking can name ``<tool_call>`` (#508)."""
        if text_filter:
            thinking, answer = (
                thinking_filter.feed(text) if thinking_filter else ("", text)
            )
            show(thinking, text_filter.feed(answer))

    def cut_loop(parts: list[str], name: str) -> bool:
        """Trim a looping tail from parts; True when there was one."""
        total = sum(map(len, parts))
        if total - checked[name] < LOOP_CHECK_EVERY:
            return False
        checked[name] = total
        text = "".join(parts)
        in_call = name == "content" and _in_tool_call(text, harmony)
        min_chars = LOOP_IN_CALL_CHARS if in_call else LOOP_CHARS
        if (start := loop_start(text, min_chars=min_chars)) is None:
            return False
        parts[:] = [text[:start]]
        return True

    for event in events:
        if "error" in event:
            error = event["error"]
            message = error.get("message", error) if isinstance(error, dict) else error
            raise ServerError(f"{server} error: {message}")
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        if isinstance(event.get("timings"), dict):
            timings = event["timings"]
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            if text := delta.get("reasoning_content"):
                reasoning.append(text)
                if on_reasoning:
                    on_reasoning(text)
            if text := delta.get("content"):
                if repair_final_chunk and choice.get("finish_reason"):
                    text = drop_repeated_token("".join(content), text)
                content.append(text)
                if text_filter is None:
                    text = "".join(content)  # with what was held back
                    begins = harmony or begins_as_harmony(text)
                    if begins is not None:
                        harmony = begins
                        text_filter = (
                            HarmonyTextFilter() if harmony else ToolCallTextFilter()
                        )
                    if begins is False:
                        # A server that sent reasoning_content has already
                        # taken the thinking out of the content.
                        thinking_filter = ThinkingFilter(
                            opened=thinks_first and not reasoning
                        )
                feed(text)
            if cut_loop(content, "content") or cut_loop(reasoning, "reasoning"):
                finish_reason = REPETITION
                break
            for part in delta.get("tool_calls") or []:
                slot = partial_calls.setdefault(
                    int(part.get("index", len(partial_calls))),
                    {"id": "", "name": "", "arguments": ""},
                )
                function = part.get("function") or {}
                if part.get("id"):
                    slot["id"] = part["id"]
                if function.get("name"):
                    slot["name"] += function["name"]
                if function.get("arguments"):
                    args = function["arguments"]
                    slot["arguments"] += (
                        args if isinstance(args, str) else json.dumps(args)
                    )
        if finish_reason == REPETITION:
            break  # closing the stream stops the server generating

    if text_filter is None:  # it ended before its format could be told: not Harmony
        text_filter = ToolCallTextFilter()
        thinking_filter = ThinkingFilter(opened=thinks_first and not reasoning)
        feed("".join(content))
    thinking, answer = thinking_filter.flush() if thinking_filter else ("", "")
    show(thinking, text_filter.feed(answer) + text_filter.flush())

    opened = thinking_filter is not None and thinking_filter.opened
    thinking, text = split_thinking("".join(content), opened)
    harmony_calls: list[ToolCall] = []
    if harmony and HARMONY_MESSAGE in text:
        harmony_thinking, text, harmony_calls = parse_harmony(text)
        thinking = "\n".join(t for t in (thinking, harmony_thinking) if t)
    if thinking:
        reasoning.insert(0, thinking)
    calls = _finish_calls(partial_calls) or harmony_calls
    usage = usage or _timings_usage(timings)
    if finish_reason in (None, "stop") and _used_up(usage, max_tokens):
        finish_reason = "length"
    # Cut as a loop, a reply is cut short as at the token limit: a call it
    # stopped in is only the part written before the loop.
    cut_short = finish_reason in ("length", REPETITION)
    if not calls:
        calls = parse_text_tool_calls(text, tools, cut_short)
    elif cut_short and (
        calls[-1].parse_error or calls[-1].note or _text_call_cut_off(text)
    ):
        # A structured call follows the same call as text on the NPU backend,
        # so when the text stopped short, the call made from it is no more
        # complete, whether or not its arguments parse. Nor is one whose
        # arguments parsed only after a repair: a call that may be cut off is
        # never repaired (#115).
        _mark_cut_off(calls[-1])
    if finish_reason == REPETITION:
        for call in calls:
            if call.cut_off:
                call.parse_error = LOOPED_CALL
    # A <tool_call> no call could be read from is taken out of the text all
    # the same, so it is kept here: a reply of only that is not empty (#224).
    unread = "" if calls else _unread_call(text)
    if calls or TOOL_CALL_OPEN in text:
        text = strip_tool_call_text(text)
    text = strip_leaked_turns(text)
    return Completion(
        content=text.strip(),
        tool_calls=calls,
        reasoning="".join(reasoning),
        finish_reason=finish_reason,
        usage=usage,
        unread_call=unread,
    )


def _unread_call(text: str) -> str:
    """The text of the first ``<tool_call>`` block in text that is not empty."""
    blocks = (block.body.strip() for block in _blocks(text))
    return next((block for block in blocks if block), "")


def _timings_usage(timings: dict[str, Any]) -> dict[str, Any]:
    """Token counts in usage's form, from llama-server's timings (#261).

    Without them a cut-off call is not asked for again, the token line reads 0
    and the benchmark has no speeds. cache_n, the start of the prompt kept
    from the request before, is in the prompt's count, and is also given as
    OpenAI's cached_tokens, since it was not read again.
    """
    # llama-server builds before cache_n do not say what they reused.
    cached = timings.get("cache_n", 0)
    read = timings.get("prompt_n")
    written = timings.get("predicted_n")
    if not (type(cached) is type(read) is type(written) is int):
        return {}
    return {
        "prompt_tokens": cached + read,
        "completion_tokens": written,
        "prompt_tokens_details": {"cached_tokens": cached},
    }


def _used_up(usage: dict[str, Any], max_tokens: int | None) -> bool:
    """Whether a reply wrote as many tokens as it was allowed.

    The NPU backend ends such a reply with "stop", not "length" (#107): its
    token count is what says it was cut off.
    """
    written = usage.get("completion_tokens")
    if not max_tokens or not isinstance(written, int):
        return False
    return written >= max_tokens


REPETITION = "repetition"  # finish_reason when a looping reply was cut off
LOOP_CHECK_EVERY = 256  # characters of new text between loop checks
LOOP_CHARS = 600  # how long one piece must repeat to count as a loop
# Inside a tool call: a file can repeat a line, as a CSV of identical rows
# does, and cut as a loop, its call was lost (#87). About Hearth's default
# max_tokens (2048), so a call cut here would have hit the limit anyway.
LOOP_IN_CALL_CHARS = 8000
_HARMONY_ENDS = ("<|end|>", "<|call|>", "<|return|>")


def _in_tool_call(text: str, harmony: bool) -> bool:
    """Whether streamed text ends inside a tool call written as text.

    A ``<tool_call>`` not yet closed, or in a Harmony reply, a message to a
    tool (``to=functions.write_file``) not yet ended.
    """
    if text.rfind(TOOL_CALL_OPEN) > text.rfind(TOOL_CALL_CLOSE):
        return True
    if not harmony:
        return False
    message = text.rfind(HARMONY_MESSAGE)
    if message == -1 or any(end in text[message:] for end in _HARMONY_ENDS):
        return False
    header_start = max(text.rfind(m, 0, message) for m in ("<|start|>", *_HARMONY_ENDS))
    return bool(_HARMONY_RECIPIENT.search(text[max(header_start, 0) : message]))


def loop_start(
    text: str, min_chars: int = LOOP_CHARS, min_repeats: int = 8, longest: int = 200
) -> int | None:
    """Where a loop begins when text ends in one piece repeated over and over.

    Small models sometimes get stuck ("user\n\nuser\n\n..." until the token
    limit). A loop is a piece of up to ``longest`` characters repeated across
    the last ``min_chars`` characters, and at least ``min_repeats`` times.
    Returns the index just after the first copy of the piece, or None.
    """
    for size in range(1, longest + 1):
        window = max(min_chars, min_repeats * size)
        if len(text) < window + size:
            return None
        if text[-window:] == text[-window - size : -size]:
            start = len(text) - window - size
            while start > 0 and text[start - 1] == text[start - 1 + size]:
                start -= 1
            return start + size
    return None


def drop_repeated_token(before: str, final_chunk: str, longest: int = 32) -> str:
    """Remove the repeated last token from the final chunk of an NPU stream.

    The repeat shows up as the text ending in the same piece twice; the longest
    such piece (up to a token's length) that lies inside the final chunk goes.
    Qwen models give each digit its own token, so a run of one digit loses only
    one: "10000" (from "1000") becomes "1000", not "100".
    """
    text = before + final_chunk
    for size in range(min(len(final_chunk), longest), 0, -1):
        if len(text) >= 2 * size and text[-size:] == text[-2 * size : -size]:
            piece = text[-size:]
            if piece.isdigit() and len(set(piece)) == 1:
                return final_chunk[:-1]
            return final_chunk[:-size]
    return final_chunk


def _finish_calls(partial_calls: dict[int, dict[str, str]]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    seen: set[str] = set()
    for index in sorted(partial_calls):
        slot = partial_calls[index]
        if not slot["name"]:
            continue
        call_id = slot["id"]
        if not call_id or call_id == "-" or call_id in seen:
            call_id = new_call_id()
        seen.add(call_id)
        arguments, error, note = parse_arguments(slot["arguments"])
        calls.append(
            ToolCall(
                id=call_id,
                name=slot["name"],
                arguments=arguments,
                # Repaired, the call goes back into the conversation as valid JSON.
                raw_arguments=json.dumps(arguments)
                if note
                else slot["arguments"] or "{}",
                parse_error=error,
                note=note,
            )
        )
    return calls


def _error_message(status: int, body: str, server: str = "Lemonade") -> str:
    try:
        error = json.loads(body).get("error", body)
    except (json.JSONDecodeError, AttributeError):
        error = body
    if isinstance(error, dict):
        error = error.get("message", error)
    return f"{server} returned HTTP {status}: {str(error)[:500]}"
