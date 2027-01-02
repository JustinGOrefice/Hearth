"""`hearth serve`: an OpenAI-compatible server in front of Lemonade or Ollama.

An editor such as VS Code can chat with any server that speaks OpenAI's Chat
Completions API, but pointed straight at Lemonade's NPU backend it gets the raw
stream: tool calls written as text, thinking mixed into the reply, a repeated
last token. This server hands each request to Hearth's client and answers
with a standard stream: thinking in ``reasoning_content``, the reply in
``content``, and each tool call as a structured ``tool_calls`` entry with its
own id. In front of Ollama it gives the model Hearth's context window, which
Ollama's own OpenAI-compatible endpoint cannot set.

For a model the server runs, only the model is shared: the editor runs its own
agent loop and tools, and Hearth's tools, permissions, memory and nudges play
no part. An image goes to the model as the editor sent it, but for a model in
images.READ_APART, whose server takes only a short prompt with one: that model
reads each image on its own first, as in the terminal, and what it read goes
in the image's place (#306).

The model ``hearth-agent`` is Hearth's own agent instead. A request for it runs
the agent loop here, in the folder the server works in, and the reply is the
agent's text with a line for each tool call. The editor sends the whole
conversation each time, as text, so the agent of a finished reply is kept for a
while: when the next request carries on the same conversation, it goes on with
the tool results it already has instead of starting again. An image sent with
the new message goes to the agent with it, so the agent's own handling
applies, such as reading it on its own first on the NPU. The checks `/image`
makes in the terminal before it attaches one are made here too (#306).
"""

from __future__ import annotations

import hashlib
import ipaddress
import itertools
import json
import os
import re
import select
import socket
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import reminders
from .agent import Agent, AgentUI, McpSource, read_apart
from .config import Settings, encode_text
from .images import KEY as ATTACHED
from .images import (
    READ_APART,
    ImageError,
    _entry,
    _reads,
    apart_notice,
    cut_off_notice,
    from_data_url,
    name_note,
    over_half,
    refuse_webp,
    set_aside,
    without_data,
)
from .llm import REPETITION, ChatClient, Completion, ServerError, ToolCall
from .mcp_tools import McpTool
from .permissions import OUTSIDE_NO_WAY_TO_ASK, READ_ONLY_REFUSAL, PermissionPolicy
from .tools import Tool, shown_lines

SERVE_HOST = "127.0.0.1"
SERVE_PORT = 13315
# The model name that stands for Hearth's own agent.
AGENT_MODEL = "hearth-agent"
READ_ONLY_NOTE = (
    "Hearth is read-only here. To let it change files and run commands, "
    "restart it with `hearth serve --mode auto`."
)
# After a call that acts was refused for someone else's text: its refusal
# says so, but the chat shows only the start of it (#339).
OUTSIDE_NOTE = (
    "Text someone else wrote, such as an email, is in this conversation, so a "
    "call that acts needs your approval, which only Hearth's own chat in the "
    "terminal can ask for."
)
# Where VS Code's own windows say a request comes from. Nothing in a browser
# can name these.
EDITOR_ORIGINS = ("vscode-webview://", "vscode-file://")
# Request fields Lemonade documents, passed on unchanged. The model, messages,
# tools, token limit and temperature are handled one by one; anything else an
# editor sends is left out.
PASSED_OPTIONS = (
    "stop",
    "top_p",
    "top_k",
    "seed",
    "repeat_penalty",
    "frequency_penalty",
    "tool_choice",
    "response_format",
    "enable_thinking",
    "thinking",
)
# How many hearth-agent conversations are kept between requests, and for how
# long one is kept unused. Each holds its whole history, tool output included.
KEPT_SESSIONS = 4
SESSION_IDLE_SECONDS = 30 * 60
# How many images' readings are kept between requests, for a model that reads
# them apart. Each is a few hundred words.
KEPT_READINGS = 64
# /v1/models, Lemonade's /api/v1/models and a bare /models all name one route.
_VERSION_PREFIX = re.compile(r"^(/api)?(/v\d+)?(?=/)")


class BadRequest(ValueError):
    """The request is not one this server can answer."""


class Forbidden(Exception):
    """The request comes from somewhere this server does not answer."""


class ClientGone(Exception):
    """The editor closed the connection, as it does when the user stops a reply."""


def chat_arguments(body: Any, settings: Settings) -> dict[str, Any]:
    """The ``ChatClient.chat`` arguments for a Chat Completions request."""
    if not isinstance(body, dict):
        raise BadRequest("the request body must be a JSON object")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a list with at least one message")
    model = body.get("model") or settings.model
    if not isinstance(model, str):
        raise BadRequest("model must be a string")
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
    temperature = body.get("temperature")
    tools = body.get("tools")
    return {
        "messages": [plain_message(message) for message in messages],
        "model": model,
        "tools": tools if isinstance(tools, list) and tools else None,
        "max_tokens": (
            max_tokens if isinstance(max_tokens, int) else settings.max_tokens
        ),
        "temperature": (
            temperature
            if isinstance(temperature, int | float)
            else settings.temperature
        ),
        # Lemonade's NPU backend repeats the last token when streaming.
        "repair_final_chunk": model.endswith("-NPU"),
        "options": {
            key: body[key] for key in PASSED_OPTIONS if body.get(key) is not None
        },
    }


def plain_message(message: Any) -> dict[str, Any]:
    """A message with its text as one string, the form Hearth itself sends.

    Editors may send the text as a list of parts, or as null beside tool
    calls. A list that holds anything but text, such as an image, is kept.
    """
    if not isinstance(message, dict) or not isinstance(message.get("role"), str):
        raise BadRequest("each message must be an object with a role")
    content = message.get("content")
    if content is None:
        return {**message, "content": ""}
    if isinstance(content, list) and all(_is_text_part(part) for part in content):
        return {**message, "content": "\n".join(part["text"] for part in content)}
    return message


def _is_text_part(part: Any) -> bool:
    return (
        isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    )


def leave_out_unread_calls(completion: Completion) -> str:
    """Leave out each call that Hearth could not read, and return a note on it.

    An editor would run a call that the token limit cut short with what there
    is of its arguments, and write the first part of a file over the whole of
    it. Without the call the reply ends as "length", which says what happened.

    It would run most others with no arguments. Those the model wrote are not
    passed on either: VS Code 1.151.1 takes what is not JSON as ``{}`` (#504).
    The note says that the call was not run and why, to the user and, as the
    editor sends the reply back with its next request, to the model.
    """
    whole = [c for c in completion.tool_calls if not c.cut_off]
    unread = [
        c
        for c in whole
        # A structured call with null or nothing for its arguments has none.
        if c.parse_error and c.raw_arguments.strip() not in ("null", "")
    ]
    completion.tool_calls = [c for c in whole if c not in unread]
    notes = [
        f"(The call to {_code(call.name, 100)} was not run, as Hearth could not "
        f"read it: {_code(call.parse_error or '', 300)}.)"
        for call in unread
    ]
    if completion.unread_call and finish_reason(completion) != "length":
        text = _code(completion.unread_call, 300)
        notes.append(
            f"(Hearth could not read this as a tool call, so nothing was run: {text}.)"
        )
    return "\n\n".join(notes)


def finish_reason(completion: Completion) -> str:
    if completion.tool_calls:
        return "tool_calls"  # the NPU backend reports "stop" for these
    if completion.finish_reason == REPETITION:
        return "length"  # cut off, which is what "length" tells a client
    if completion.finish_reason == "tool_calls":
        return "stop"  # none of its calls could be read
    return completion.finish_reason or "stop"


def usage_counts(completion: Completion) -> dict[str, Any] | None:
    """Token counts as Lemonade gave them, with the total filled in."""
    if not completion.usage:
        return None
    usage = dict(completion.usage)
    usage.setdefault(
        "total_tokens",
        int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)),
    )
    return usage


def completion_body(completion: Completion, model: str) -> dict[str, Any]:
    """A whole reply, for a request that did not ask for a stream."""
    message: dict[str, Any] = {"role": "assistant", "content": completion.content}
    if completion.reasoning:
        message["reasoning_content"] = completion.reasoning
    if completion.tool_calls:
        message["content"] = completion.content or None
        message["tool_calls"] = [call.to_message() for call in completion.tool_calls]
    body: dict[str, Any] = {
        "id": _new_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason(completion),
            }
        ],
    }
    if usage := usage_counts(completion):
        body["usage"] = usage
    return body


def _new_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def _wants_usage(body: dict[str, Any]) -> bool:
    options = body.get("stream_options")
    return isinstance(options, dict) and bool(options.get("include_usage"))


class ChunkStream:
    """Sends a reply as Chat Completions chunks while it arrives."""

    def __init__(self, send: Callable[[dict[str, Any]], None], model: str) -> None:
        self._send = send
        self._base = {
            "id": _new_id(),
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
        }
        self._opened = False  # the first chunk, which names the role, has gone
        self._answering = False  # the reply's first visible text has gone

    def reasoning(self, text: str) -> None:
        self._delta({"reasoning_content": text})

    def text(self, text: str) -> None:
        if not self._answering:
            text = text.lstrip()  # such as the blank lines after </think>
            if not text:
                return
            self._answering = True
        self._delta({"content": text})

    def finish(
        self, completion: Completion, include_usage: bool, note: str = ""
    ) -> None:
        """Send the note, the tool calls, why the reply ended and the token counts."""
        if not self._answering and completion.content:
            # None of the reply streamed as its answer, as when thinking never
            # reached </think>: send it now, so that the reply is not empty.
            self.text(completion.content)
        if note:
            self.text(f"\n\n{note}")
        for index, call in enumerate(completion.tool_calls):
            self._delta({"tool_calls": [{"index": index, **call.to_message()}]})
        self._delta({}, finish_reason(completion))
        if include_usage and (usage := usage_counts(completion)):
            self._send({**self._base, "choices": [], "usage": usage})

    def _delta(self, delta: dict[str, Any], finish: str | None = None) -> None:
        if not self._opened:
            delta = {"role": "assistant", **delta}
            self._opened = True
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        self._send({**self._base, "choices": [choice]})


# The lines the agent's work leaves in a reply beside the model's own text,
# which `agent_turns` takes out again.
_STEP_LINE = re.compile(
    rf"^> ([●⎿✗] .*|{re.escape(READ_ONLY_NOTE)}|{re.escape(OUTSIDE_NOTE)})(\n|$)",
    re.MULTILINE,
)
# The lines `Transcript.reminder` leaves at its end. One further up is the
# model's own, as in a README it wrote.
_REMINDER_LINES = re.compile(
    r"(?:^> \*\*Reminders?:\*\* `[^`\n]*` *(?:\n+|\Z))+\Z", re.MULTILINE
)
# The line a call starts with, which names its tool.
_CALL_LINE = re.compile(r"^> ● \*\*(?P<tool>[^*\n]+)\*\*", re.MULTILINE)
# How the refusal of a call held for someone else's text begins, up to the
# tool that brought the text in: "Not done: NAME needs the user's approval,
# because text someone else wrote, from ".
_HELD = re.compile(
    re.escape(OUTSIDE_NO_WAY_TO_ASK.split("{tool}")[0]).replace(
        re.escape("{call}"), r"\S+"
    )
)


class Transcript(AgentUI):
    """Writes the agent's work into one chat reply, as Markdown.

    The model's text goes out as it arrives. Each tool call adds two quoted
    lines, the ones the terminal shows:

        > ● **read_file** `README.md`
        > ⎿ `# Hearth` (+265 lines)
    """

    def __init__(
        self,
        say: Callable[[str], None],
        think: Callable[[str], None],
        check: Callable[[], None] = lambda: None,
    ) -> None:
        self._say = say
        self._think = think
        self._check = check  # raises once nobody is reading the reply
        self._ends_with = ""  # "text" or "steps", once something has been said
        self._in_message = False  # the model's current message has shown text
        self._last_shown = False  # the message before this point showed text
        # The last note the agent has added since the model's last message.
        self._noticed = ""
        self._thinking = False  # the current message has shown thinking
        self._part_thinking = False  # an earlier message has
        self.refused = False  # a call was refused in read-only mode
        # A call that acts was refused for someone else's text (#339).
        self.held = False

    def text(self, chunk: str) -> None:
        if not self._in_message:
            chunk = chunk.lstrip()  # such as the blank lines after </think>
            if not chunk:
                return
            self._begin("text")
            self._in_message = True
        self._say(chunk)

    def reasoning(self, chunk: str) -> None:
        if self._part_thinking:
            self._think("\n\n")  # between one step's thinking and the next's
            self._part_thinking = False
        self._thinking = True
        self._think(chunk)

    def end_message(self) -> None:
        self._last_shown = self._in_message
        self._part_thinking = self._part_thinking or self._thinking
        self._in_message = self._thinking = False
        self._noticed = ""

    def tool_start(self, tool: str, summary: str) -> None:
        # The tool before this one may have run for minutes, so look again
        # before something is run for a reader who has left.
        self._check()
        self._step(" ".join(filter(None, [f"● **{tool}**", _code(summary, 100)])))

    def tool_end(self, tool: str, result: str, ok: bool) -> None:
        lines = result.strip().splitlines() or [""]
        shown = shown_lines(tool, lines)
        hidden = len(lines) - len(shown)
        more = f"(+{hidden} lines)" if hidden else ""
        mark = "⎿" if ok else "✗"
        self._step(" ".join(filter(None, [mark, _code(shown[0], 110), more])))
        for line in shown[1:]:
            # With the mark, `turn_text` takes it out again.
            self._step(f"{mark} {_code(line, 110)}")

    def tool_failed(self, call: ToolCall, kind: str, error: str) -> None:
        # Only read-only mode is what READ_ONLY_NOTE is about. In auto mode a
        # call that has to ask is refused too, as there is no one to ask, and
        # its refusal says why (#339): --mode auto would not change it.
        if kind == "denied" and error.startswith(READ_ONLY_REFUSAL):
            self.refused = True
        if kind == "denied" and _HELD.match(error):
            self.held = True

    def notice(self, text: str) -> None:
        # Such as the agent's note that it stopped at the step limit.
        self._noticed = text
        self._paragraph(text)

    def finish(self, reply: str) -> None:
        """Send a reply of which nothing has shown, and the read-only note.

        A reply that never closed its thinking streamed only as thinking, so
        the chat would show no answer at all. A note the agent added after
        the model's last message is in the reply `run` returns, and has shown.
        One from before it, such as the note that an image is read on its own
        first, is not, nor is the note that the request was over the server's
        prompt limit.
        """
        noted = self._noticed and self._noticed in reply
        if not (self._last_shown or noted):
            self._paragraph(reply.strip())
        if self.refused:
            self._begin("steps")
            self._say(f"> {READ_ONLY_NOTE}\n")
        if self.held:
            self._begin("steps")
            self._say(f"> {OUTSIDE_NOTE}\n")

    def reminder(self, text: str, label: str = "Reminder") -> None:
        """A reminder that has come due, below the reply, as in the terminal."""
        self._paragraph(f"> **{label}:** {_code(text, len(text))}")

    def _paragraph(self, text: str) -> None:
        if text:
            self._begin("text")
            self._say(text)

    def _step(self, line: str) -> None:
        self._begin("steps")
        # Two spaces end the line without ending the quote, so the calls of
        # one step stay together.
        self._say(f"> {line}  \n")

    def _begin(self, kind: str) -> None:
        """Part text from what came before it, and tool lines from text."""
        if self._ends_with == "text":
            self._say("\n\n")
        elif self._ends_with == "steps" and kind == "text":
            self._say("\n")  # the blank line that ends the quote
        self._ends_with = kind


def _code(text: str, limit: int) -> str:
    """Text as one line of inline code, so that Markdown in it is not read."""
    text = " ".join(text.split()).replace("`", "'")
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return f"`{text}`" if text else ""


# What VS Code writes around the user's words: the time, and reminders for its
# own agent that hold a listing of the workspace. They come again with every
# turn of the conversation, about 500 tokens each time, and the agent has the
# date and its own tools for the rest.
EDITOR_NOTES = ("system_reminder", "current_datetime")
# How VS Code's agent host begins the text for something attached. Its extension
# puts all that is attached in one block instead.
ATTACHED_TEXTS = (
    "Attached image ",
    "Attached document: ",
    "Image file at path ",
    "<attachment ",
)
ATTACHED_BLOCK = "<attachments>"
# What marks a message the user wrote in VS Code's chat (its code, 1.151.1): the
# extension's tag around their words, and the time the agent host puts first.
# The agent host's own request for a chat's title has the time too, but not the
# chat's system prompt, which says this.
WRITTEN_TAG = "<userRequest>"
TIME_TAG = "<current_datetime>"
CHAT_PROMPT = "using Copilot SDK in VS Code"


def without_editor_notes(text: str) -> str:
    """The text with each of an editor's notes cut out, tags and all.

    A search from one tag to the next, and not a pattern: a pattern that
    spans from an opening tag to its closing one takes time that grows with
    the square of the text when the text is full of opening tags.
    """
    for name in EDITOR_NOTES:
        opening, closing = f"<{name}>", f"</{name}>"
        kept: list[str] = []
        at = 0
        while (start := text.find(opening, at)) >= 0:
            end = text.find(closing, start + len(opening))
            if end < 0:
                break  # never closed: no later one is closed either
            kept.append(text[at:start])
            at = end + len(closing)
        text = "".join([*kept, text[at:]])
    return text


def rejoined(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages, with each image back in the user's message it came in.

    VS Code's Custom Endpoint sends a message that has an image as several
    user messages: the text before the image, the image alone, and the text
    after it (its code, 1.151.1). So a user message that is only images
    belongs to the one before it (#306), and the text after it is looked at:
    see _goes_on. Two messages that both have text stay apart: each may be a
    question.
    """
    out: list[dict[str, Any]] = []
    after_images = False  # the message before this one is only images
    for message in messages:
        images = message["role"] == "user" and _only_images(message["content"])
        beside = bool(out) and out[-1]["role"] == message["role"] == "user"
        if beside and (images or (after_images and _goes_on(out[-1], message))):
            before = out.pop()
            parts = [*_parts(before["content"]), *_parts(message["content"])]
            message = {**before, "content": parts}
        out.append(message)
        after_images = images
    return out


def _goes_on(before: dict[str, Any], message: dict[str, Any]) -> bool:
    """Whether the user's message, which has text, is more of the one before
    it, which ends in an image.

    It can also be the user's next one: VS Code's agent host puts the question
    before the image, and keeps no reply for a message that was stopped or
    refused. Joined to that, the old image would be refused again, or read
    again for both. So it goes on only where nothing came before the image,
    where the image is in the extension's block of what is attached, or where
    it is text for something else attached.
    """
    said = "".join(_texts(before))
    return (
        not said.strip()
        or ATTACHED_BLOCK in said
        or "".join(_texts(message)).startswith(ATTACHED_TEXTS)
    )


def _texts(message: dict[str, Any]) -> list[str]:
    parts = _parts(message["content"])
    return [part["text"] for part in parts if _is_text_part(part)]


def _parts(content: Any) -> list[Any]:
    return content if isinstance(content, list) else [{"type": "text", "text": content}]


def _only_images(content: Any) -> bool:
    return isinstance(content, list) and all(
        _is_image_part(part) or (_is_text_part(part) and not part["text"].strip())
        for part in content
    )


def agent_turns(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]]]:
    """The conversation so far, and the new request and its images, as the
    agent takes them.

    The agent brings its own system prompt and tools, so only what the user
    and the assistant said is kept, as text. The tool lines of an earlier reply
    go too: a model that reads them as its own words starts writing such lines
    where it should call the tool, and takes the read-only note for still true.
    So do the notes an editor adds to the user's messages.

    The images of the request go to the agent in the form of images attached
    in the terminal, each named by its place in the conversation: "image 1",
    "image 2". An earlier message keeps only their names, as the agent's own
    old images do, with their data set aside for view_image. A conversation
    that carries on keeps them as the terminal does: the image for the next
    message, or what the model read in it.
    """
    turns: list[dict[str, Any]] = []
    pictures: list[list[Any]] = []  # each turn's image parts
    for message in rejoined(messages):
        role, content = message["role"], message.get("content")
        if role not in ("user", "assistant"):
            continue
        parts: list[Any] = []
        if isinstance(content, list):
            if role == "user":
                parts = [p for p in content if _is_image_part(p)]
            content = "\n".join(p["text"] for p in content if _is_text_part(p))
        text = turn_text(role, content if isinstance(content, str) else "")
        if text or parts:
            turns.append({"role": role, "content": text})
            pictures.append(parts)
    if not turns or turns[-1]["role"] != "user":
        raise BadRequest(
            "the last message must be the user's, and have text or an image"
        )
    names = (f"image {number}" for number in itertools.count(1))
    for turn, parts in zip(turns[:-1], pictures[:-1], strict=True):
        if parts:
            turn[ATTACHED] = [_earlier_image(part, next(names)) for part in parts]
    images = [_editor_image(part, next(names)) for part in pictures[-1]]
    return turns[:-1], turns[-1]["content"], images


def _is_image_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") == "image_url"


def _editor_image(part: dict[str, Any], name: str) -> dict[str, Any]:
    """An `image_url` part as the agent takes an attached image. Only a
    `data:` URL is read: the server fetches nothing an editor points to."""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not url:
        raise BadRequest(f"{name} has no url, and an image_url part needs one")
    try:
        return from_data_url(url, name)
    except ImageError as exc:
        raise BadRequest(str(exc)) from None


def _earlier_image(part: dict[str, Any], name: str) -> dict[str, Any]:
    """An earlier message's image: not shown, and kept to be looked at again.
    One that cannot be read has only its name, as the user cannot take it
    back."""
    try:
        image = _editor_image(part, name)
    except BadRequest:
        return {"name": name}
    return set_aside(image, image["data"])


def read_in_vscode(messages: list[dict[str, Any]]) -> bool:
    """Whether the reply to this request goes to VS Code's chat, where the user
    reads it.

    VS Code also asks for what it never shows, such as a title for the chat or
    a summary of it, and nobody may read what a script gets. So this goes by
    what marks a message of the chat, not by what marks the others: a reminder
    given to one that is not known here would be lost (#397).
    """
    said = "".join(_texts(rejoined(messages)[-1]))
    prompts = (m for m in messages if m["role"] == "system")
    return WRITTEN_TAG in said or (
        TIME_TAG in said and any(CHAT_PROMPT in "".join(_texts(m)) for m in prompts)
    )


def answered_messages(messages: list[dict[str, Any]]) -> int:
    """How many of the messages the assistant has answered: those before its
    last reply. An empty reply, as one stopped by the user can be, is none."""
    replies = (
        at
        for at, message in enumerate(messages)
        if message["role"] == "assistant"
        and (message["content"] or message.get("tool_calls"))
    )
    return max(replies, default=0)


def new_question(messages: list[dict[str, Any]]) -> int | None:
    """Which message is the user's latest, or None if it has been answered."""
    asked = (at for at, m in enumerate(messages) if m["role"] == "user")
    latest = max(asked, default=-1)
    return latest if latest >= answered_messages(messages) else None


def editor_images(messages: list[dict[str, Any]]) -> list[dict[int, dict[str, Any]]]:
    """Each message's images, by their place among its parts, and named by
    their place in the conversation, as agent_turns names them.

    BadRequest says why an image of the user's new question cannot be read. In
    any other message such an image has only its name: the user cannot take it
    back, and the rest of the chat would be refused with it.
    """
    question = new_question(messages)
    names = (f"image {number}" for number in itertools.count(1))
    out: list[dict[int, dict[str, Any]]] = []
    for at, message in enumerate(messages):
        content, images = message["content"], {}
        for place, part in enumerate(content if isinstance(content, list) else []):
            if not _is_image_part(part):
                continue
            name = next(names)
            try:
                images[place] = _editor_image(part, name)
            except BadRequest:
                if at == question:
                    raise
                images[place] = {"name": name}
        out.append(images)
    return out


def numbered_after(
    kept: list[dict[str, Any]],
    history: list[dict[str, Any]],
    images: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The request's images, numbered after all those a conversation that
    carries on has had. The editor may not send its earlier images back,
    while the agent kept for it still has them, under their names."""
    sent = sum(len(turn.get(ATTACHED) or []) for turn in history)
    had = sum(len(message.get(ATTACHED) or []) for message in kept)
    if had <= sent:
        return images
    return [
        {**image, "name": f"image {number}"}
        for number, image in enumerate(images, had + 1)
    ]


def images_for(
    agent: Agent, images: list[dict[str, Any]], entry: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """The request's images as the agent takes them, once they have passed the
    checks `/image` makes in the terminal; ImageError says which they failed.

    entry: the model's in the server's list. Where that is not known, or does
    not say whether the model reads images, a new run sends them, as the
    terminal does, and one that carries on does as it did before.
    """
    reads = _reads(entry) if entry else None
    if reads is not None:
        agent.reads_images = reads
    if not agent.reads_images:
        # Only their names go to the model. Kept with their data they would
        # count towards the budget, and push earlier turns out for nothing.
        return [without_data(image) for image in images]
    for image in images:
        refuse_webp(image, agent.settings.model, entry)
    if over := over_half(images, agent.image_budget):
        raise ImageError(
            f"The images of this message come to {over}. Send fewer in one "
            "message, or smaller ones."
        )
    return images


def outside_in_steps(
    messages: list[dict[str, Any]],
    tools: dict[str, Tool],
    from_others: Iterable[str] = (),
) -> str | None:
    """The tool that brought text someone else wrote into the conversation,
    by the step lines of the earlier replies the editor sends back, or None.

    For an agent made again from them, whose run before is no longer kept:
    after 30 minutes, more chats, a run that failed or an edit (#339). The
    editor sends no tool results, so a call of a tool whose entry lists it in
    from_others counts whatever came back, as in outside_source. A copy of
    such a line in the model's own text could only make Hearth ask more.
    from_others: those tools by name, for the ones whose server has stopped.
    Another server's tool can have the name by now.
    """
    named = set(from_others)
    for message in messages:
        content = message.get("content")
        if message.get("role") != "assistant":
            continue
        if isinstance(content, list):
            content = "\n".join(p["text"] for p in content if _is_text_part(p))
        if not isinstance(content, str):
            continue
        for line in _CALL_LINE.finditer(content):
            tool = tools.get(line["tool"])
            if isinstance(tool, McpTool) and tool.outside_text:
                return tool.name
            if line["tool"] in named:
                return line["tool"]
    return None


def turn_text(role: str, text: str) -> str:
    """What the agent takes of one message's text; empty if nothing."""
    if role == "assistant":
        text = _STEP_LINE.sub("", _REMINDER_LINES.sub("", text))
        text = re.sub(r"\n{3,}", "\n\n", text)
    else:
        text = without_editor_notes(text)
    return text.strip()


Conversation = tuple[tuple[str, str], ...]


def conversation_key(turns: list[dict[str, Any]]) -> Conversation:
    """Who said what, to tell whether a request carries on a kept conversation.

    Spacing is left out: an editor may tidy the spaces and line breaks of a
    reply before it sends it back. So are images, and with them a message
    that was only an image: an editor may not send its images back. And so is
    where one of the user's messages ends and the next begins, as VS Code
    sends the text around an image apart (`rejoined`).
    """
    said = (
        (role, " ".join(word for turn in run for word in turn["content"].split()))
        for role, run in itertools.groupby(turns, key=lambda turn: turn["role"])
    )
    return tuple((role, text) for role, text in said if text)


class Sessions:
    """The agents of recent hearth-agent conversations, kept for their next turn.

    The editor sends a conversation back as text, without the tool output, so
    a new run reads the same files again, at about 15 s a step on the NPU. An
    agent is kept under the conversation as the editor will send it back, its
    last reply included. The folder and permissions are the server's, the same
    for every request, so what was said is all there is to match.
    """

    def __init__(
        self,
        limit: int = KEPT_SESSIONS,
        idle_seconds: float = SESSION_IDLE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limit = limit
        self._idle = idle_seconds
        self._clock = clock
        # Least recently used first: a dict keeps the order of insertion.
        self._kept: dict[Conversation, tuple[float, Agent]] = {}
        self._lock = threading.Lock()  # each request runs on a thread of its own

    def take(self, key: Conversation) -> Agent | None:
        """The agent kept for this conversation, which is then no longer kept.

        Taking it out means that a second request for the same conversation,
        sent while the first runs, starts a new run instead of sharing it.
        """
        with self._lock:
            self._forget_idle()
            kept = self._kept.pop(key, None)
            return kept[1] if kept else None

    def keep(self, key: Conversation, agent: Agent) -> None:
        with self._lock:
            self._forget_idle()
            self._kept.pop(key, None)
            self._kept[key] = (self._clock(), agent)
            while len(self._kept) > self._limit:
                del self._kept[next(iter(self._kept))]

    def _forget_idle(self) -> None:
        now = self._clock()
        for key, (used, _) in list(self._kept.items()):
            if now - used > self._idle:
                del self._kept[key]


class Readings:
    """What the model read in the images of recent requests, by image and message.

    The editor sends the whole conversation each turn, its images included,
    and a reading takes a minute or two on the NPU (#305).
    """

    def __init__(self, limit: int = KEPT_READINGS) -> None:
        self._limit = limit
        # Least recently used first, as in Sessions.
        self._kept: dict[tuple[str, str], dict[str, Any]] = {}
        self._lock = threading.Lock()  # each request runs on a thread of its own

    def find(
        self, model: str, image: dict[str, Any], text: str, new: bool
    ) -> dict[str, Any] | None:
        """What was read in the image, or None. A message not answered yet asks
        something of its own, so the reading must be one for that text. For
        an answered one any reading of the image will do: the editor may not
        send its text back as it was."""
        key = self._key(model, image, text)
        with self._lock:
            if key not in self._kept and not new:
                same = (kept for kept in reversed(self._kept) if kept[0] == key[0])
                key = next(same, key)
            read = self._kept.pop(key, None)
            if read is not None:
                self._kept[key] = read
            return read

    def keep(
        self, model: str, image: dict[str, Any], text: str, read: dict[str, Any]
    ) -> None:
        key = self._key(model, image, text)
        with self._lock:
            self._kept.pop(key, None)
            self._kept[key] = read
            while len(self._kept) > self._limit:
                del self._kept[next(iter(self._kept))]

    @staticmethod
    def _key(model: str, image: dict[str, Any], text: str) -> tuple[str, str]:
        picture = hashlib.sha256(f"{model}\n{image['data']}".encode())
        return picture.hexdigest(), hashlib.sha256(encode_text(text)).hexdigest()


class _WatchedModel:
    """The model server for one request, giving up once the editor has stopped reading."""

    def __init__(self, client: ChatClient, check: Callable[[], None]) -> None:
        self._client = client
        self._check = check

    def chat(self, messages: list[dict[str, Any]], **arguments: Any) -> Completion:
        self._check()  # before the model is put to work for nobody
        return self._client.chat(messages, **arguments, on_event=self._check)

    def __getattr__(self, name: str) -> Any:
        # What the agent reads of its server, as in the terminal: its name for
        # the system prompt, and whether it drops a cut-off call (#125).
        if name.startswith("_"):  # not looked for on the server
            raise AttributeError(name)
        return getattr(self._client, name)


def is_local_name(host: str) -> bool:
    """True for a name or address that means this computer."""
    host = host.strip("[]").rstrip(".").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


def from_browser(origin: str | None) -> bool:
    """True for a request that a browser made, for a page or an extension.

    A browser names where a request comes from on any that can change
    something, and what runs in it can neither leave that out nor make it up.
    Editors and scripts name nothing. Refusing every origin but an editor's
    own costs nothing: no page could read a reply from this server, which
    sends none of the headers that would allow it.
    """
    return origin is not None and not origin.strip().lower().startswith(EDITOR_ORIGINS)


class ProxyServer(ThreadingHTTPServer):
    """Serves the server's models, and Hearth's agent, to OpenAI-compatible clients.

    Each request runs on a thread of its own.
    """

    daemon_threads = True
    # On Windows this option lets a second server take a port that is in use,
    # and which of the two then gets a request is anyone's guess.
    allow_reuse_address = os.name != "nt"
    # How many connections wait while `hearth serve` loads the model and takes
    # none (#396). Of the usual 5, Windows refuses the sixth.
    request_queue_size = 64

    def __init__(
        self,
        address: tuple[str, int],
        client: ChatClient,
        settings: Settings,
        log: Callable[[str], None] | None = None,
        cwd: Path | None = None,
        context_tokens: int = 32768,
        mcp: McpSource | None = None,
    ) -> None:
        super().__init__(address, _Handler)
        # One set of MCP servers for the process, shared by its sessions.
        self.mcp = mcp
        self.client = client
        self.settings = settings
        self.log = log or (lambda line: None)
        # What the agent works with: its folder, the model's context window,
        # and what it may do. Nobody can be asked from here, so `ask` is
        # `readonly`.
        self.cwd = (cwd or Path.cwd()).resolve()
        self.context_tokens = context_tokens
        self.agent_mode = "auto" if settings.permission_mode == "auto" else "readonly"
        self.sessions = Sessions()
        self.readings = Readings()

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host!s}:{port}/v1"

    def handle_error(self, request: Any, client_address: Any) -> None:
        # An editor that drops its connection between requests is no fault of
        # the server's, and not worth the traceback that is printed otherwise.
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: ProxyServer
    _streaming = False  # this request's event stream has started
    _unread = False  # part of this request may not have been read

    def do_GET(self) -> None:  # noqa: N802 - the name http.server looks for
        self._answer(self._get)

    def do_POST(self) -> None:  # noqa: N802 - the name http.server looks for
        self._answer(self._post)

    def _answer(self, respond: Callable[[], None]) -> None:
        """Run one request; whatever goes wrong, the editor is told."""
        self._streaming = self._unread = False
        try:
            try:
                self._check_caller()
                respond()
            except ClientGone:
                raise
            except Forbidden as exc:
                # The request's body may not have been read, so nothing more
                # can be read from this connection.
                self.close_connection = self._unread = True
                self._fail(403, str(exc), "forbidden")
            except BadRequest as exc:
                self._fail(400, str(exc), "invalid_request_error")
            except ServerError as exc:
                self._fail(502, str(exc), "upstream_error")
            except Exception as exc:  # noqa: BLE001 - a bug must not hang the editor
                self._fail(500, f"{type(exc).__name__}: {exc}", "server_error")
        except ClientGone:
            self.close_connection = True
            self.server.log("  the client stopped the reply")
        if self._unread:
            self._let_the_client_finish()

    def _let_the_client_finish(self) -> None:
        """Take in what the client is still sending before the connection closes.

        Closing with some of a request unread makes Windows reset the
        connection, and the reset can reach the client before the answer it
        was just sent, which is then lost.
        """
        deadline = time.monotonic() + 2
        try:
            self.connection.shutdown(socket.SHUT_WR)  # the answer is complete
            self.connection.settimeout(0.5)
            while time.monotonic() < deadline and self.connection.recv(65536):
                pass
        except OSError:
            pass  # it has gone, or has nothing more to send

    def _get(self) -> None:
        if self._route() != "/models":
            self._fail(404, f"There is no GET {self.path} here.", "not_found")
            return
        models = self.server.client.list_models()
        agent = {"id": AGENT_MODEL, "object": "model", "owned_by": "hearth"}
        self._json(200, {"object": "list", "data": [*models, agent]})

    def _post(self) -> None:
        # Read the body even for an unknown path, so that it is not taken for
        # the next request on this connection.
        body = self._body()
        if self._route() != "/chat/completions":
            self._fail(404, f"There is no POST {self.path} here.", "not_found")
            return
        self._chat(body)

    def _chat(self, body: Any) -> None:
        arguments = chat_arguments(body, self.server.settings)
        client, model = self.server.client, arguments["model"]
        if model == AGENT_MODEL:
            self._agent_chat(body, arguments["messages"])
            return
        stream = ChunkStream(self._event, model) if body.get("stream") else None
        thought: list[str] = []  # the readings, for a reply that is not streamed
        if model in READ_APART:
            arguments["messages"] = self._read_apart(
                arguments["messages"],
                model,
                stream.reasoning if stream else thought.append,
            )
        if stream:
            completion = client.chat(
                **arguments,
                on_text=stream.text,
                on_reasoning=stream.reasoning,
                on_event=self._check_client,
            )
            note = leave_out_unread_calls(completion)
            self._log_usage(model, completion)
            stream.finish(completion, _wants_usage(body), note)
            self._event("[DONE]")
            self._end_events()
        else:
            completion = client.chat(**arguments, on_event=self._check_client)
            note = leave_out_unread_calls(completion)
            self._log_usage(model, completion)
            completion.content = f"{completion.content}\n\n{note}".strip()
            completion.reasoning = "".join([*thought, completion.reasoning])
            self._json(200, completion_body(completion, model))

    def _read_apart(
        self,
        messages: list[dict[str, Any]],
        model: str,
        think: Callable[[str], None],
    ) -> list[dict[str, Any]]:
        """The messages with what the model read in each image in its place.

        The readings go to think as they stream, as in the terminal. One made
        for an earlier request is used again. BadRequest says which image of
        the new question cannot be read, before any is.
        """
        messages = rejoined(messages)
        answered = answered_messages(messages)
        question = new_question(messages)
        out: list[dict[str, Any]] = []
        for at, images in enumerate(editor_images(messages)):
            message = messages[at]
            if not images:
                out.append(message)
                continue
            parts = list(message["content"])
            text = without_editor_notes(
                "\n".join(part["text"] for part in parts if _is_text_part(part))
            ).strip()
            for place, image in images.items():
                name = image["name"]  # one that cannot be read has only this
                if "data" in image:
                    new, asked = at >= answered, at == question
                    read = self._reading(model, image, text, new, asked, think)
                    image = {**read, "name": name}
                parts[place] = {"type": "text", "text": name_note(image)}
            out.append(plain_message({**message, "content": parts}))
        return out

    def _reading(
        self,
        model: str,
        image: dict[str, Any],
        text: str,
        new: bool,
        asked: bool,
        think: Callable[[str], None],
    ) -> dict[str, Any]:
        """What the model read in the image for a message, now or before.

        new: the message has no answer yet; asked: it is the one to answer now.
        """
        settings, readings = self.server.settings, self.server.readings
        read = readings.find(model, image, text, new)
        # Asked again, a reading that was cut off may come out whole, but not
        # at a temperature of 0.
        again = asked and settings.temperature > 0
        if read is not None and not (again and read.get("cut_off")):
            return read
        think(apart_notice(image, model) + "\n\n")
        watched = _WatchedModel(self.server.client, self._check_client)
        read = read_apart(watched, settings, model, image, text, think)
        if read.get("cut_off"):
            think("\n\n" + cut_off_notice(read, settings.max_tokens))
        think("\n\n")
        readings.keep(model, image, text, read)
        self.server.log(f"  {model}: read {image['name']} on its own first")
        return read

    def _log_usage(self, model: str, completion: Completion) -> None:
        """Log what a reply cost, before the end of the reply is sent.

        A client acts on a reply as soon as it has all of it. Nothing about
        the request should still be happening here by then.
        """
        calls = len(completion.tool_calls)
        self.server.log(
            f"  {model}: {completion.usage.get('prompt_tokens', '?')} in / "
            f"{completion.usage.get('completion_tokens', '?')} out tokens, "
            f"{calls} tool call{'s' if calls != 1 else ''}"
        )

    def _agent_chat(self, body: dict[str, Any], messages: list[dict[str, Any]]) -> None:
        """Answer with Hearth's own agent: its loop and tools run here."""
        self._require_this_computer()
        server = self.server
        history, request, images = agent_turns(messages)
        said: list[str] = []  # streamed or not, to know the reply as it was sent
        thought: list[str] = []
        stream = ChunkStream(self._event, AGENT_MODEL) if body.get("stream") else None

        def say(text: str) -> None:
            said.append(text)
            if stream:
                stream.text(text)

        transcript = Transcript(
            say, stream.reasoning if stream else thought.append, self._check_client
        )
        model = _WatchedModel(server.client, self._check_client)
        # Asked only for a message with images, and before the kept agent is
        # taken: while the server answers, that one stays where it is.
        entry = _entry(server.client, server.settings.model) if images else None
        key = conversation_key(history)
        agent = server.sessions.take(key)
        carried_on = agent is not None
        if agent is None:
            agent = Agent(
                client=model,
                settings=server.settings,
                policy=PermissionPolicy(mode=server.agent_mode),
                cwd=server.cwd,
                ui=transcript,
                context_tokens=server.context_tokens,
                messages=list(history),  # a copy: the agent adds to it
                mcp=server.mcp,
            )
            agent.ctx.no_terminal_chat = True
            agent.sync_mcp_tools()
            listed = server.mcp.from_others() if server.mcp else ()
            agent.outside_from = outside_in_steps(messages, agent.tools, listed)
        else:
            # Its history holds the earlier turns' tool calls and results.
            agent.client, agent.ui = model, transcript
            images = numbered_after(agent.messages, history, images)
        if images:
            try:
                images = images_for(agent, images, entry)
            except ImageError as exc:
                # The run has taken nothing of this message, so the next one
                # can still carry it on.
                if carried_on:
                    server.sessions.keep(key, agent)
                raise BadRequest(str(exc)) from None
        # Where the model must, the agent reads each image apart first (#305).
        transcript.finish(agent.run(request, images))
        # Kept before the end of the reply is sent, as the editor may send the
        # next message as soon as it has that. A run that fails is not kept.
        turns = [*history, {"role": "user", "content": request}]
        if reply := turn_text("assistant", "".join(said)):
            turns.append({"role": "assistant", "content": reply})
        server.sessions.keep(conversation_key(turns), agent)
        # Streamed, as VS Code asks for it, a reminder is sent at once. In a
        # reply sent whole it could still be lost after it is off the list.
        if stream and read_in_vscode(messages):
            self._show_due(transcript)
        stats = agent.last_stats
        usage = {
            "prompt_tokens": stats.prompt_tokens,
            "completion_tokens": stats.completion_tokens,
        }
        whole = Completion(
            content="".join(said),
            reasoning="".join(thought),
            usage=usage if any(usage.values()) else {},
        )
        # Before the end of the reply is sent, as for a model's own reply.
        server.log(
            f"  {AGENT_MODEL}: {stats.steps} step{'s' if stats.steps != 1 else ''}, "
            f"{stats.tool_calls} tool call{'s' if stats.tool_calls != 1 else ''}, "
            f"{stats.prompt_tokens} in / {stats.completion_tokens} out tokens"
            + (", carrying on the conversation" if carried_on else "")
        )
        if stream:
            stream.finish(whole, _wants_usage(body))
            self._event("[DONE]")
            self._end_events()
        else:
            self._json(200, completion_body(whole, AGENT_MODEL))

    def _show_due(self, transcript: Transcript) -> None:
        """Show the reminders that have come due, if the editor is still there.
        The reply is whole by now, so nothing but that ends it with an error."""

        def show(text: str) -> None:
            transcript.reminder(text)
            # Writing to an editor that has just gone raises nothing.
            self._check_client()

        self._check_client()
        try:
            reminders.show_due(self.server.settings.reminders_path, show)
        except ClientGone:
            raise
        except Exception as exc:  # noqa: BLE001 - such as an odd date in the file
            path = self.server.settings.reminders_path
            known = isinstance(exc, reminders.ReminderFileError)
            text = str(exc) if known else f"could not read {path}: {exc}"
            self.server.log(f"  Reminders: {text}")
            transcript.reminder(text, "Reminders")

    def _check_caller(self) -> None:
        """Refuse what a page or an extension in the user's browser sends.

        A browser can reach this server like any other program here, and in
        auto mode the agent runs commands for whoever asks. A request from a
        browser names its origin. A page can also give this computer a name
        of its own, so that its requests look like those of the server's own
        pages and name none: then the name they were sent to gives them away.
        """
        if from_browser(self.headers.get("Origin")):
            raise Forbidden("This server does not answer requests from a browser.")
        try:
            host = urlsplit(f"//{self.headers.get('Host', '')}").hostname or ""
        except ValueError:
            host = ""
        if self._on_this_computer() and not is_local_name(host):
            raise Forbidden(
                "A request made on this computer must be sent to localhost, "
                f"not to {host or 'a server without a name'!r}."
            )

    def _on_this_computer(self) -> bool:
        return is_local_name(str(self.client_address[0]))

    def _require_this_computer(self) -> None:
        """Refuse a request for the agent that was made on another computer.

        The agent reads files, and in auto mode changes them and runs
        commands, so listening on another address must not offer it to the
        network.
        """
        if not self._on_this_computer():
            raise Forbidden(
                f"{AGENT_MODEL} only answers requests made on this computer."
            )

    # -- reading ---------------------------------------------------------------

    def _route(self) -> str:
        path = urlsplit(self.path).path.rstrip("/")
        return _VERSION_PREFIX.sub("", path)

    def _body(self) -> Any:
        try:
            length = int(self.headers.get("Content-Length", ""))
            if length < 0:
                raise ValueError
        except ValueError:
            # Where the body ends is unknown, so whatever follows on this
            # connection cannot be read as the next request.
            self.close_connection = self._unread = True
            raise BadRequest("the request needs a Content-Length header") from None
        try:
            return json.loads(self.rfile.read(length))
        except ValueError as exc:  # bad UTF-8 or bad JSON
            raise BadRequest("the request body is not valid JSON") from exc

    def _check_client(self) -> None:
        """Raise ClientGone once the editor has closed the connection.

        Tool calls and Harmony thinking are hidden, so nothing is written
        while the model produces them, and a write is otherwise the only way
        to learn that nobody is reading. A closed connection reads as empty.
        So does one whose client has only finished sending, which HTTP clients
        do not do while they wait for a reply.
        """
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if readable and not self.connection.recv(1, socket.MSG_PEEK):
                raise ClientGone
        except OSError as exc:
            raise ClientGone from exc

    # -- writing ---------------------------------------------------------------

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if self.close_connection:
                # Tell the client, so that it does not send its next request
                # on a connection that is about to close.
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
        except OSError as exc:
            raise ClientGone from exc

    def _fail(self, status: int, message: str, kind: str) -> None:
        """Report an error: as the response, or in a stream that has started."""
        if status >= 500:
            self.server.log(f"  {message}")
        error = {"error": {"message": message, "type": kind}}
        if not self._streaming:
            self._json(status, error)
            return
        # The status line has gone, so the error ends the stream, with no
        # [DONE] after it: the way Lemonade reports one mid-stream.
        self._event(error)
        self._end_events()

    def _event(self, payload: dict[str, Any] | str) -> None:
        """Send one server-sent event, opening the stream at the first."""
        data = payload if isinstance(payload, str) else json.dumps(payload)
        try:
            if not self._streaming:
                self._streaming = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
            self._write_chunk(f"data: {data}\n\n".encode())
        except OSError as exc:
            raise ClientGone from exc

    def _end_events(self) -> None:
        try:
            self._write_chunk(b"")  # the empty chunk that ends a chunked body
        except OSError as exc:
            raise ClientGone from exc

    def _write_chunk(self, data: bytes) -> None:
        self.wfile.write(b"%X\r\n%b\r\n" % (len(data), data))
        self.wfile.flush()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # The request line is the client's text: keep its control characters
        # out of the terminal.
        line = format % args
        self.server.log("".join(c if c.isprintable() else "?" for c in line))
