"""Terminal interface: an interactive chat, one prompt with -p, `serve`, or
`reminders`."""

from __future__ import annotations

import argparse
import codecs
import concurrent.futures
import contextlib
import dataclasses
import difflib
import io
import json
import locale
import math
import os
import re
import select
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple, TextIO

import httpx

from . import __version__, memory, notify, reminders, sessions, times, voice
from .agent import (
    LEAST_ROOM,
    TOOL_LIST_TOKENS,
    Agent,
    AgentUI,
    McpSource,
    context_length,
    context_window,
    is_turn_start,
    outside_source,
    read_schema_tokens,
    schema_tokens,
    tool_tokens,
)
from .config import (
    BACKENDS,
    CONTEXT_MARGIN,
    DEFAULT_MODEL,
    DEFAULT_PORT,
    MAX_PORT,
    OLLAMA_PORT,
    PERMISSION_MODES,
    Settings,
    candidate_base_urls,
    is_wsl,
    normalize_base_url,
)
from .images import (
    ImageError,
    _entry,
    _reads,
    as_path,
    describe,
    image_paths,
    image_readers,
    images_elsewhere,
    over_half,
    read_image,
    reads_images,
    refuse_webp,
    split_path,
    starts_with_a_file,
)
from .llm import ChatClient, LemonadeClient, OllamaClient, ServerError
from .mcp_config import INSTALL_HINT, McpConfig, extra_installed, load_config
from .mcp_tools import Form, FormAnswer, FormField, McpTool
from .permissions import PermissionPolicy
from .serve import AGENT_MODEL, SERVE_HOST, SERVE_PORT, ProxyServer
from .tokens import text_tokens
from .tools import (
    Tool,
    default_tools,
    format_todos,
    list_reminders,
    repeats,
    shown_lines,
    start_only_programs_on_the_path,
    truncate,
    users_environment,
)

HELP = """\
Commands:
  /help            show this help
  /models          list the models the server has downloaded
  /model NAME      switch model (Lemonade's NPU models end in -NPU)
  /mode MODE       permissions: ask, auto or readonly
  /image PATH [question]  attach an image to your next message, or ask
                   about it now (a path dragged into a message is attached too)
  /image clear     take back the images attached
  /voice           talk instead of typing: Enter on an empty line records,
                   and replies are read aloud (/voice again turns it off)
  /combat          swearing, jokes and roasts in replies (/combat again
                   turns it off)
  /todos           show the current checklist
  /mcp             show the MCP servers and their tools
  /memory          show what the assistant remembers about you
  /memory edit     open those facts in your editor
  /forget N        remove fact N, as /memory numbers them
  /reminders       list the reminders that are set
  /reminders cancel N  remove reminder N
  /reset           start a new conversation
  /sessions        list saved conversations
  /resume [N]      go back to a saved conversation
  /exit            quit (Ctrl-D works too)
Ctrl-C stops the current reply, or the wait for a model to load.
Several lines in one message: end a line with \\ to go on in the next, or
write the lines between two lines of \"\"\"."""

# A line that is only this opens a message of several lines, and closes it.
BLOCK = '"""'
# Seconds to wait for more of a paste after one of its lines has arrived.
PASTE_WAIT = 0.05

WSL_HINT = """\
If Lemonade runs on Windows: WSL2 cannot reach Windows' localhost by default.
Fix it one of these ways:
  1. Mirrored networking (recommended). Add to C:\\Users\\<you>\\.wslconfig:
         [wsl2]
         networkingMode=mirrored
     then run `wsl --shutdown` from PowerShell and reopen WSL.
  2. Or start Lemonade listening on all interfaces (`lemonade serve --host
     0.0.0.0`) and point Hearth at it with HEARTH_BASE_URL."""


class Style:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)


class TerminalUI(AgentUI):
    def __init__(self, out: TextIO | None = None, color: bool | None = None) -> None:
        self.out = out = out or sys.stdout
        if color is None:
            color = out.isatty() and "NO_COLOR" not in os.environ
        self.style = Style(color)
        self._streaming = False
        self._thinking = False

    def _write(self, text: str) -> None:
        self.out.write(text)
        self.out.flush()

    def text(self, chunk: str) -> None:
        if self._thinking:
            self._write("\n")
            self._thinking = False
        if not self._streaming:
            chunk = chunk.lstrip("\n")
            if not chunk:
                return
            self._streaming = True
        self._write(_plain(chunk))

    def reasoning(self, chunk: str) -> None:
        self._thinking = True
        self._write(self.style.dim(_plain(chunk)))

    def end_message(self) -> None:
        if self._streaming or self._thinking:
            self._write("\n")
        self._streaming = self._thinking = False

    def tool_start(self, tool: str, summary: str) -> None:
        summary = " ".join(_visible(summary).split())
        if len(summary) > 100:
            summary = summary[:97] + "..."
        self._write(self.style.cyan(f"● {tool}") + self.style.dim(f" {summary}") + "\n")

    def tool_end(self, tool: str, result: str, ok: bool) -> None:
        # The result is a command's output, a file or a web page, so its
        # first line can hold anything: an escape sequence in it cleared the
        # screen or set the window's title (#158). Lines end at \n alone, so
        # that a \r inside one is shown too. A tab is shown as a terminal
        # shows it; the cut comes first, so a huge line costs nothing.
        lines = result.strip().replace("\r\n", "\n").split("\n")
        shown = shown_lines(tool, lines)
        preview = [_visible(line[:110].expandtabs())[:110] for line in shown]
        hidden = len(lines) - len(shown)
        more = f" (+{hidden} lines)" if hidden else ""
        mark = self.style.dim("  ⎿ ") if ok else self.style.red("  ✗ ")
        self._write(mark + self.style.dim(preview[0] + more) + "\n")
        for line in preview[1:]:
            self._write("    " + self.style.dim(line) + "\n")

    def confirm(
        self,
        tool: Tool,
        args: dict[str, Any],
        outside: str | None = None,
        cwd: Path | None = None,
    ) -> str | None:
        """outside: the tool that brought text someone else wrote into the
        conversation, when that is why the call asks (#339). cwd: the working
        directory, whose computer is not another one."""
        # The user decides from this text whether the command runs, so it must
        # show every character of it: a raw carriage return or escape sequence
        # could overwrite or hide part of the line (#90). Other tools' arguments
        # go through json.dumps, which escapes them already.
        if tool.name == "bash":
            detail = _visible(str(args.get("command")))
        else:
            detail = _describe_call(tool, args)
        if note := tool.confirm_note(args, cwd):
            detail += f"\n  {_visible(note)}"
        what = tool.name
        if isinstance(tool, McpTool):
            # The server's tool name is the server's text: shown escaped too.
            what += (
                f" ({_visible(tool.bare_name)}, from the MCP server "
                f"{_visible(tool.server)})"
            )
        self._write(self.style.yellow(f"\nAllow {what}?") + f"\n  {detail}\n")
        if outside is not None:
            self._write(
                "  Text someone else wrote is in the conversation, from "
                f"{_visible(outside)}.\n"
            )
        if outside is not None or tool.asks_always(args, cwd):
            choices = "  [y]es / [n]o: "
        elif covers := tool.always_covers(args, cwd):
            # Less than the whole tool: say how much, in the entry's words.
            choices = (
                f"  [y]es / [n]o / [a]lways for this session, for {_visible(covers)}: "
            )
        else:
            choices = "  [y]es / [n]o / [a]lways for this session: "
        try:
            return input(choices)
        except EOFError:
            # Ctrl-D at a terminal is a no, which ends the turn (#230). Input
            # piped in that has run out has nobody behind it, as with
            # `cat log | hearth -p`: the call is refused and the turn goes on.
            return "n" if stdin_is_terminal() else None

    def ask_form(self, form: Form) -> FormAnswer:
        """Put an MCP server's question to the user: the answers by field,
        or None if they said no.

        The message and the labels are the server's text, so they are shown
        with control characters escaped, under a line of Hearth's own that
        says who is asking. An empty line takes a field's default, skips a
        field that is not required, and otherwise declines.
        """
        self.end_message()
        self._write(
            self.style.yellow(
                f"\nThe MCP server {_visible(form.server)} asks, before it "
                f"runs {_visible(form.tool)}:"
            )
            + "\n"
        )
        message = _plain(form.message.strip())
        if len(message) > _FORM_MESSAGE_LIMIT:
            message = message[:_FORM_MESSAGE_LIMIT] + "\n(the rest is cut)"
        if message:
            self._write("  " + message.replace("\n", "\n  ") + "\n")
        answers: dict[str, Any] = {}
        try:
            picked = True
            for field in form.fields:
                answer, typed = self._ask_field(field)
                if answer is _DECLINED:
                    return None
                if answer is not _SKIPPED:
                    answers[field.name] = answer
                picked = picked and typed
            # Picking one of the server's own choices by its number is the
            # answer. Anything else typed, and anything left as the server
            # set it, is confirmed before it goes: an empty line must never
            # be all it takes to say yes.
            only = form.fields[0] if len(form.fields) == 1 else None
            if only is None or only.kind != "choice" or not only.required or not picked:
                sure = input(f"  Send this to {_visible(form.server)}? [y]es / [n]o: ")
                if sure.strip().lower() not in {"y", "yes"}:
                    return None
        except EOFError:
            return None
        return answers

    def _ask_field(self, field: FormField) -> tuple[Any, bool]:
        """One field's answer, and whether the user typed it. An answer that
        was not typed is the field's default, or no answer at all."""
        label = _visible(field.label)
        if field.description:
            label += f" ({_visible(field.description)})"
        if field.default is not None:
            blank = f"Enter for {_visible(_shown_default(field))}"
        elif field.required:
            blank = "Enter to decline"
        else:
            blank = "Enter to skip"
        if field.choices:
            self._write(f"  {label}\n")
            for number, choice in enumerate(field.choices, 1):
                self._write(f"    {number}. {_visible(choice.label)}\n")
            many = field.kind == "choices"
            prompt = (
                f"  Numbers, with commas between them ({blank}): "
                if many
                else f"  Number ({blank}): "
            )
        elif field.kind == "yes_no":
            prompt = f"  {label} [y]es / [n]o ({blank}): "
        else:
            prompt = f"  {label} ({blank}): "
        for _ in range(_FORM_TRIES):
            typed = input(prompt).strip()
            if not typed:
                if field.default is not None:
                    return field.default, False
                return (_DECLINED if field.required else _SKIPPED), False
            answer = _field_answer(field, typed)
            if answer is not None:
                return answer, True
            self._write("  " + self.style.dim(_FORM_HINTS[field.kind]) + "\n")
        return _DECLINED, False

    def agree(self, question: str) -> bool:
        """A yes-or-no question of Hearth's own. Ctrl-C, or the end of
        input, is a no."""
        try:
            answer = input(f"{question} [y]es / [n]o: ")
        except (EOFError, KeyboardInterrupt):
            self._write("\n")
            return False
        return answer.strip().lower() in ("y", "yes")

    def send_heard(self, text: str) -> bool:
        """Show the words heard in voice mode (#168), and whether the user
        says to send them. Enter does; Ctrl-C, or the end of input, does not."""
        self._write(self.style.dim("Heard: ") + _plain(text) + "\n")
        try:
            answer = input("Send it? [Enter] yes / [n]o: ")
        except (EOFError, KeyboardInterrupt):
            self._write("\n")
            answer = "n"
        if answer.strip().lower() in ("", "y", "yes"):
            return True
        # Up at the prompt then brings the words back, to put them right.
        if (line_editor := sys.modules.get("readline")) is not None:
            line_editor.add_history(text)
        elif (line := console_line(text)) and not console_key_waiting():
            # The Windows console has no history to add to, but keeps each
            # line it reads: the words are typed in and read back, showing
            # them again. Keys already waiting, such as a next message typed
            # ahead, would be read in their place, and the words left for the
            # prompt.
            try:
                if type_into_console(line + "\r"):
                    self._write(self.style.dim("Up brings it back: "))
                    input()
            except (EOFError, KeyboardInterrupt):
                # Words typed in and not read yet would be read at the prompt,
                # or by the shell once Hearth ends.
                clear_console_input()
                self._write("\n")
        return False

    def notice(self, text: str) -> None:
        self.info(text)

    # These three also show text that is not Hearth's own: a todo or a
    # remembered fact the model wrote, a model's name or an error as the
    # server gave it, and `hearth serve`'s log of what a client asked for.
    def info(self, text: str) -> None:
        self._write(self.style.dim(_plain(text)) + "\n")

    def blank_line(self) -> None:
        self._write("\n")

    def warn(self, text: str) -> None:
        self._write(self.style.yellow(_plain(text)) + "\n")

    def error(self, text: str) -> None:
        self._write(self.style.red(_plain(text)) + "\n")


# A server's message with its question is cut past this many characters.
_FORM_MESSAGE_LIMIT = 6000
# How many answers that do not fit a field are taken before it is a no.
_FORM_TRIES = 3
_DECLINED: Any = object()
_SKIPPED: Any = object()
_FORM_HINTS = {
    "choice": "Type the number of one of the choices.",
    "choices": "Type the numbers of the choices, such as 1, 3.",
    "yes_no": "Type y or n.",
    "number": "Type a number.",
    "integer": "Type a whole number.",
    "text": "Type an answer.",
}


def _field_answer(field: FormField, typed: str) -> Any:
    """What the user typed, as the value the server gets. None if it does
    not fit the field."""
    if field.kind == "choice":
        picked = _picked(field, [typed])
        return picked[0] if picked else None
    if field.kind == "choices":
        return _picked(field, typed.split(","))
    if field.kind == "yes_no":
        answer = typed.lower()
        if answer in {"y", "yes"}:
            return True
        return False if answer in {"n", "no"} else None
    if field.kind == "text":
        return typed
    try:
        if field.kind == "integer":
            return int(typed)
        number = float(typed)
    except ValueError:
        return None
    # "nan" and "inf" are floats to Python, and nothing JSON can carry.
    return number if math.isfinite(number) else None


def _picked(field: FormField, numbers: list[str]) -> list[str] | None:
    """The values of the choices typed by number, or None if one is not there."""
    values: list[str] = []
    for number in numbers:
        number = number.strip()
        if not number.isascii() or not number.isdigit():
            return None
        if not 1 <= int(number) <= len(field.choices):
            return None
        values.append(field.choices[int(number) - 1].value)
    return values


def _shown_default(field: FormField) -> str:
    """A field's default as the user would type it."""
    default = field.default
    if field.kind == "yes_no":
        return "yes" if default else "no"
    values = default if isinstance(default, list) else [default]
    if field.choices:
        numbers = [
            str(number)
            for number, choice in enumerate(field.choices, 1)
            if choice.value in values
        ]
        if numbers:
            return ", ".join(numbers)
    return str(default)


def _visible(text: str) -> str:
    """Text with what a terminal would not show written as escapes, such as \\r.

    Control characters (newlines and tabs too), invisible format characters
    (such as bidirectional overrides and zero-width spaces) and spaces other
    than the plain one can move the cursor, recolour, reorder or hide text, so
    the terminal would not show what is really there (#90). So can letters that
    are drawn as nothing (_BLANK). They are written as Python writes them, as in
    repr. When anything is escaped, a backslash is doubled too, so that a shown
    \\n can only mean a newline.
    """
    hidden = [not c.isprintable() for c in text]
    for found in _BLANK.finditer(text):
        at = found.start()
        # One after a symbol asks for its picture, as in many an emoji.
        picture = found[0] == "\ufe0f" and unicodedata.category(text[at - 1]) == "So"
        hidden[at] = not (at and picture)
    if not any(hidden):
        return text
    return "".join(
        ascii(c)[1:-1] if hide else "\\\\" if c == "\\" else c
        for c, hide in zip(text, hidden, strict=True)
    )


# Characters that Python calls printable and a terminal draws as nothing or as a
# space: fillers of Hangul, Khmer, Mongolian and Braille, and the marks that pick
# a variant of the letter before them. Ten of those can spell ten letters.
_BLANK = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180d\u180f\u2800\u3164\ufe00-\ufe0f"
    "\uffa0\U000e0100-\U000e01ef]"
)


# Control characters: C0 but for tab and newline, DEL, and C1, where \x9b
# starts an escape sequence as \x1b[ does.
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _plain(text: str) -> str:
    """Text of several lines with its control characters written as escapes.

    For a reply, a notice or a log line, which the terminal must show without
    acting on: an escape sequence in it could clear the screen, set the
    window's title or, in some terminals, write to the clipboard (#158).
    Newlines and tabs stay, and so does everything `_visible` escapes beyond
    control characters: a reply may well hold a no-break space, or an emoji
    joined by zero-width characters. A line break written \\r\\n is kept
    as one.
    """
    if not _CONTROLS.search(text):
        return text
    return _CONTROLS.sub(lambda m: repr(m[0])[1:-1], text.replace("\r\n", "\n"))


def _always_asks(tool: Tool) -> str:
    """The mark for a tool in always_ask, with the calls its entry's `unless`
    lets through: "always asks, unless domain is light"."""
    unless = getattr(tool, "unless", None)
    if not unless:
        return "always asks"
    spared = " and ".join(
        f"{_visible(argument)} is {_visible(' or '.join(sorted(values)))}"
        for argument, values in unless.items()
    )
    return f"always asks, unless {spared}"


def _describe_call(tool: Tool, args: dict[str, Any]) -> str:
    """The arguments of a call, after what is worth checking first: who a
    message goes to, and dates and times in words."""
    when = _describe_times(tool, args)
    if isinstance(tool, McpTool) and (send := _describe_send(args, when)):
        return send
    if not isinstance(tool, McpTool):
        shown = {k: _cut(v) if k in _FILE_TEXT else v for k, v in _edit(args).items()}
        return "\n  ".join([*when, _as_json(shown)])
    return "\n  ".join([*when, _describe_args(args)])


# The arguments of Hearth's own tools that hold a file's text. Only these are
# cut in a question: a path, an address, a search or a fact can have the part
# that matters at its end.
_FILE_TEXT = {"content", "old_text", "new_text"}


def _edit(args: dict[str, Any]) -> dict[str, Any]:
    """The arguments, where an edit's two texts begin alike for so long that a
    cut would hide the change: then from shortly before it."""
    old, new = args.get("old_text"), args.get("new_text")
    if not isinstance(old, str) or not isinstance(new, str):
        return args
    skip = len(os.path.commonprefix([old, new])) - 40
    if skip < 100:
        return args
    alike = f"({skip:,} characters that stay as they are) ..."
    return {**args, "old_text": alike + old[skip:], "new_text": alike + new[skip:]}


def _as_json(shown: dict[str, Any]) -> str:
    return json.dumps(shown, indent=2).replace("\n", "\n  ")


def _describe_args(args: dict[str, Any]) -> str:
    """The arguments as JSON, with each long value cut. An object's fields are
    cut one by one: Outlook takes an event's times and guests in one `body`,
    where a long text would hide them (#251)."""
    shown = {
        k: {name: _cut(field) for name, field in v.items()}
        if isinstance(v, dict)
        else _cut(v)
        for k, v in args.items()
    }
    return _as_json(shown)


# Words of an argument's name that say who a message goes to: to,
# toRecipients, bcc_addresses, forward_to. In the order they are shown. A name
# that is not a recipient's can hold one (a calendar's `to` day): it is then
# only shown first, which costs nothing.
_RECIPIENT_WORDS = ("to", "cc", "bcc", "recipient", "recipients")
_NAME_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")
# How far into the arguments a recipient is looked for: Microsoft's mail
# tools put them in a message inside the arguments.
_SEND_DEPTH = 2
# Text that starts as a JSON object or list does, after what a parser may skip.
_OBJECT_TEXT = re.compile(r"[\s\ufeff]*[\[{]")
# What `_as_object` gives for such text that Python cannot read.
_UNREAD = object()
# A name in JSON text: a string with a colon after it.
_JSON_NAME = re.compile(r'"((?:[^"\\]|\\.)*)"\s*:')


def _describe_send(args: dict[str, Any], when: Sequence[str] = ()) -> str | None:
    """The arguments of a call that sends a message, with who it goes to
    first and in full, then JSON text that could not be read, in full, then
    the subject, then its times (`when`), then the rest. None for a call that
    has neither of the first two.

    The user decides from this whether a message goes out. An email the model
    read can tell it to forward the user's mail elsewhere, and that shows in
    the recipients (#167). So no recipient is cut, as a long value is in
    `_describe_args`, and each is on a line of its own. Nor is JSON text
    Python cannot read, which the server may still read, with recipients past
    where it would be cut.
    """
    recipients, unread, subjects, rest = _send_fields(args, (), 0)
    if not recipients and not unread:
        return None
    recipients.sort(key=lambda field: field[0])
    lines: list[str] = []
    for _, name, value in recipients:
        shown = [json.dumps(who) for who in _each(value)] or ["(none)"]
        label = f"{_label(name)}: "
        lines.append(label + shown[0])
        lines += [" " * len(label) + who for who in shown[1:]]
    for name, value in unread:
        lines.append(
            f"{_label(name)} (JSON Hearth could not read, shown in full): "
            + json.dumps(value)
        )
    for name, value in subjects:
        lines.append(f"{_label(name)}: {json.dumps(_cut(value))}")
    text = "\n  ".join([*lines, *when])
    return f"{text}\n  {_describe_args(rest)}" if rest else text


def _label(name: str) -> str:
    """An argument's name at the start of a line. The model can make one up,
    so one with a space in it, or a letter that may look like one, is quoted:
    it cannot pass for words of Hearth's own."""
    plain = name.isascii() and " " not in name
    return _visible(name) if plain else json.dumps(name)


def _send_fields(
    args: dict[str, Any], path: tuple[str, ...], depth: int
) -> tuple[
    list[tuple[int, str, Any]],
    list[tuple[str, Any]],
    list[tuple[str, Any]],
    dict[str, Any],
]:
    """The recipients (with their place in `_RECIPIENT_WORDS`), the JSON text
    that could not be read, the subjects and what is left, each named by its
    path: message.toRecipients."""
    recipients: list[tuple[int, str, Any]] = []
    unread: list[tuple[str, Any]] = []
    subjects: list[tuple[str, Any]] = []
    rest: dict[str, Any] = {}
    for key, value in args.items():
        words = _name_words(str(key))
        name = ".".join((*path, str(key)))
        if (rank := _recipient_rank(words)) is not None:
            recipients.append((rank, name, value))
        elif "subject" in words:
            subjects.append((name, value))
        elif depth >= _SEND_DEPTH:
            rest[key] = value
        elif (inner := _as_object(value)) is _UNREAD:
            # In full only if it may say who a message goes to: a file that
            # starts with "{" is cut, like any long argument.
            if _names_recipient(value):
                unread.append((name, value))
            else:
                rest[key] = value
        elif isinstance(inner, dict):
            found, not_read, titles, left = _send_fields(
                inner, (*path, str(key)), depth + 1
            )
            recipients += found
            unread += not_read
            subjects += titles
            if inner is not value:
                # Text is shown as the text the server gets, cut like any
                # long argument.
                rest[key] = value
            elif left or not value:
                rest[key] = left
        else:
            rest[key] = value
            # A list of messages, each with recipients of its own.
            for number, item in enumerate(inner if isinstance(inner, list) else ()):
                found, not_read, _, _ = _send_fields(
                    {f"{key}[{number}]": item},
                    path,
                    depth if isinstance(item, dict) else depth + 1,
                )
                recipients += found
                unread += not_read
    return recipients, unread, subjects, rest


def _name_words(name: str) -> list[str]:
    """The words of an argument's name, in lower case: toRecipients is to,
    recipients. "to" counts at either end only: saveToSentItems is not a
    recipient."""
    words = [word.lower() for word in _NAME_WORD.findall(name)]
    if "to" not in (words[:1] + words[-1:]):
        words = [word for word in words if word != "to"]
    return words


def _recipient_rank(words: list[str]) -> int | None:
    """The place in `_RECIPIENT_WORDS` of the first of a name's words that
    says who a message goes to, or None for a name that says none."""
    ranks = [i for i, word in enumerate(_RECIPIENT_WORDS) if word in words]
    return ranks[0] if ranks else None


def _names_recipient(text: str) -> bool:
    """Whether JSON text has a name in it that says who a message goes to.
    A name written with escapes, \\u0062cc, is read as the server reads it."""
    for match in _JSON_NAME.finditer(text):
        name = match[1]
        if "\\" in name:
            try:
                name = json.loads(f'"{name}"')
            except ValueError:
                continue
        if _recipient_rank(_name_words(name)) is not None:
            return True
    return False


def _as_object(value: Any) -> Any:
    """A JSON object written as text, as that object, to look for recipients
    in; `_UNREAD` for text that starts as one does but cannot be read here;
    anything else as it is.

    A model can send an argument that takes an object as JSON text instead,
    and the server may read the text as the object. Microsoft's mail servers
    take the message as an object, and a send whose message came as text
    would show its recipients only in the arguments, cut after 200
    characters (#167). The server's parser may read text Python's does not:
    nested deeper than Python goes, as JavaScript's reads, or after a byte
    order mark, which some skip."""
    if isinstance(value, str) and _OBJECT_TEXT.match(value):
        try:
            parsed = json.loads(value, parse_int=_whole)
        except (ValueError, RecursionError):
            return _UNREAD
        if isinstance(parsed, dict | list):
            return parsed
    return value


def _whole(digits: str) -> int | str:
    """A JSON integer as a number, or as its digits past the 4300 that
    Python turns into one: a parser in JavaScript reads a longer one."""
    try:
        return int(digits)
    except ValueError:
        return digits


def _each(value: Any) -> list[Any]:
    """A recipient argument as a list: one address, a list of them, or none."""
    if value is None or value == "" or value == []:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


# A start's word in an argument's name, and its end's: startTime and endTime.
# Not from and to: a call that moves an event can name its old time and its
# new one that way.
_START_AND_END = (("start", "end"), ("begin", "end"),
                  ("from", "until"), ("since", "until"))  # fmt: skip
# Names of an argument, as `_squashed` writes them, that says an event is a
# whole day: Google's allDay, Microsoft's isAllDay.
_ALL_DAY = {"allday", "isallday", "alldayevent", "isalldayevent"}
# What may follow the word that a time's name shares with its zone's:
# startDateTime and startTimeZone.
_TIME_WORD = re.compile(r"(?:datetime|date|time|at)$")
# How far into the arguments a time is looked for: Microsoft's findMeetingTimes
# has body.timeConstraint.timeSlots[0].start.dateTime.
_TIME_DEPTH = 6
# How many are told in words. A calendar's call has one or two, and a table of
# dates would push the question off the screen.
_TIME_LIMIT = 20


def _describe_times(tool: Tool, args: dict[str, Any]) -> list[str]:
    """The dates and times in a call in words, as lines to go above its
    arguments: "Friday, December 25, 2026, 1:00 PM to 2:00 PM" (#251).

    They are known by their shape, not by the tool, so any server's calendar
    gets this. A start and its end alone need no name; anything else is
    told by the name of its argument.
    """
    takes = tool.parameters.get("properties")
    opened: dict[str, Any] = {}
    for key, value in args.items():
        schema = takes.get(key) if isinstance(takes, dict) else None
        # An object sent as JSON text is looked into, as `_send_fields` does,
        # but not a file or a note that the tool takes as text.
        opened[key] = value if _takes_text(schema) else _as_object(value)
    found = _time_fields(opened, "", "", 0)
    lines: list[str] = []
    for field in found[:_TIME_LIMIT]:
        first, *rest = field.lines
        alone = field.is_pair and len(found) == 1
        lines.append(first if alone else f"{field.names}: {first}")
        lines += [f"  {line}" for line in rest]
    if len(found) > _TIME_LIMIT:
        lines.append(f"(and {len(found) - _TIME_LIMIT} more dates or times)")
    return lines


def _takes_text(schema: Any) -> bool:
    """Whether an argument's schema lets it be text: "type": "string", or
    that as one of several, as a Python server writes `str | None`."""
    if not isinstance(schema, dict):
        return False
    kinds: list[Any] = [schema]
    for word in ("anyOf", "oneOf"):
        if isinstance(choices := schema.get(word), list):
            kinds += [choice for choice in choices if isinstance(choice, dict)]
    return any(
        kind.get("type") == "string"
        or (isinstance(kind.get("type"), list) and "string" in kind["type"])
        for kind in kinds
    )


class _TimeField(NamedTuple):
    """A time in a call's arguments, or a start and its end."""

    names: str
    is_pair: bool
    lines: list[str]


def _time_fields(value: Any, path: str, zone: str, depth: int) -> list[_TimeField]:
    """The times in an object or a list among the arguments, in its order.

    path: where it is, as body.events[0]. zone: the time zone named in what it
    is in, for the times that have none beside them.
    """
    members: dict[str, Any] = {}
    if isinstance(value, dict):
        dot = "." if path else ""
        members = {f"{dot}{key}": item for key, item in value.items()}
    elif isinstance(value, list):
        members = {f"[{number}]": item for number, item in enumerate(value)}
    if depth > _TIME_DEPTH:
        return []
    zones = _zones(members)
    all_day = any(
        _squashed(name) in _ALL_DAY and str(item).lower() == "true"
        for name, item in members.items()
    )
    found: dict[str, times.Time] = {}
    for name, item in members.items():
        if (given := _time_at(item, _zone_for(name, zones, zone))) is not None:
            found[name] = given
    ends = _ends(found)
    told_with_start = set(ends.values())
    fields: list[_TimeField] = []
    for name, item in members.items():
        if name in found and name not in told_with_start:
            other = ends.get(name)
            names = _label(path + name)
            end = None
            whole_days = all_day
            if other is not None:
                names += f" and {_label(path + other)}"
                end = found[other]
                # Google's API has {"date": ...} for each in an all-day event,
                # in place of {"dateTime": ...}.
                whole_days = whole_days or all(
                    isinstance(members[one], dict) and found[one].whole_day
                    for one in (name, other)
                )
            lines = times.in_words(found[name], end, reminders.zone(), whole_days)
            fields.append(_TimeField(names, other is not None, lines))
        elif name not in found:
            fields += _time_fields(
                item, path + name, _zone_for(name, zones, zone), depth + 1
            )
    return fields


def _time_at(value: Any, zone: str) -> times.Time | None:
    """The time a value is: ISO text, or an object that only holds one, as
    Microsoft's {"dateTime": ..., "timeZone": ...} and Google's {"date": ...}."""
    if isinstance(value, str):
        return times.read_time(value, zone)
    if not isinstance(value, dict):
        return None
    if any(isinstance(item, (dict, list)) for item in value.values()):
        return None
    zones = _zones(value)
    found = [
        (_squashed(name), given)
        for name, item in value.items()
        if isinstance(item, str)
        and (given := times.read_time(item, _zone_for(name, zones, zone)))
    ]
    if len(found) != 1 or found[0][0] not in {"datetime", "date"}:
        return None
    return found[0][1]


def _ends(found: dict[str, times.Time]) -> dict[str, str]:
    """The name of the end that belongs to each start, where that is certain:
    the names, side by side, differ in nothing but the word for it."""
    by_name: dict[str, list[str]] = {}
    for name in found:
        by_name.setdefault(name.lower(), []).append(name)
    ends: dict[str, str] = {}
    paired: set[str] = set()  # in one pair at most
    for lowered, names in by_name.items():
        for start, end in _START_AND_END:
            others = by_name.get(lowered.replace(start, end), [])
            if start not in lowered or len(names) > 1 or len(others) != 1:
                continue
            pair = {names[0], others[0]}
            if not pair & paired and times.can_pair(found[names[0]], found[others[0]]):
                ends[names[0]] = others[0]
                paired |= pair
    return ends


def _zones(members: dict[str, Any]) -> dict[str, str]:
    """The time zones named in an object, by what comes before "time zone" in
    the name: "" for timeZone and "start" for startTimeZone."""
    zones: dict[str, str] = {}
    for name, item in members.items():
        squashed = _squashed(name)
        for word in ("timezone", "tz"):
            if isinstance(item, str) and squashed.endswith(word):
                zones[squashed.removesuffix(word)] = item
                break
    return zones


def _zone_for(name: str, zones: dict[str, str], outer: str) -> str:
    """The time zone of the time under a name: the one for it (startTimeZone
    for startDateTime), or else the object's, or else that of what it is in."""
    squashed = _squashed(name)
    own = zones.get(squashed) or zones.get(_TIME_WORD.sub("", squashed))
    return own or zones.get("") or outer


def _squashed(name: str) -> str:
    """A name's letters and digits, in lower case: start_time and startTime
    are one, and start_1 and start_2 are two."""
    return "".join(c for c in name.lower() if c.isascii() and c.isalnum())


def _cut(value: Any) -> Any:
    """The value, or the start of a long one and how much is not shown."""
    more = len(str(value)) - 200
    return value if more <= 0 else f"{str(value)[:200]}... ({more:,} more characters)"


def port_number(value: str) -> int:
    """--port: 0, for any free one, to 65535."""
    try:
        port = int(value)
    except ValueError:
        port = -1
    if not 0 <= port <= MAX_PORT:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a port: give a number from 0 to {MAX_PORT}"
        )
    return port


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="hearth",
        description="A personal assistant that runs locally: on an NPU through "
        "Lemonade, or on a GPU through Ollama.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["serve", "mcp", "reminders"],
        help="serve: offer the model, and Hearth's agent, to editors as an "
        "OpenAI-compatible server. mcp login NAME / mcp logout NAME: sign in "
        "to an MCP server that uses OAuth, or forget its tokens. reminders: "
        "list the reminders that are set; with --watch, show each as a desktop "
        "notification when it is due",
    )
    parser.add_argument("action", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("server", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument(
        "-p",
        "--prompt",
        help="answer one prompt and exit; text piped in is added to the prompt",
    )
    parser.add_argument("-m", "--model", help="model name, as the server lists it")
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        help="model server; by default, whichever answers first",
    )
    parser.add_argument(
        "--base-url",
        help="server URL, such as http://localhost:13305 (Lemonade) or "
        "http://localhost:11434 (Ollama)",
    )
    parser.add_argument(
        "-c",
        "--continue",
        dest="continue_",
        action="store_true",
        help="go on with the newest conversation saved in this folder",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="list the saved conversations and go on with the one you pick",
    )
    parser.add_argument("--mode", choices=PERMISSION_MODES, help="permission mode")
    parser.add_argument(
        "--voice",
        action="store_true",
        help="start the chat with voice on: Enter on an empty line records what "
        "you say, and replies are read aloud (needs the voice extra)",
    )
    parser.add_argument(
        "--combat",
        action="store_true",
        help="have replies swear, joke and roast you; what Hearth writes to files "
        "or sends is asked to stay clean",
    )
    parser.add_argument("--cwd", type=Path, help="working directory for tools")
    parser.add_argument(
        "--doctor", action="store_true", help="check the setup and exit"
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="with reminders: keep running, and show each reminder as a desktop "
        "notification when it is due",
    )
    parser.add_argument(
        "--host", default=SERVE_HOST, help="with serve: address to listen on"
    )
    parser.add_argument(
        "--port",
        type=port_number,
        default=SERVE_PORT,
        help="with serve: port to listen on",
    )
    parser.add_argument("--version", action="version", version=f"hearth {__version__}")
    return parser.parse_args(argv)


def build_settings(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    if args.base_url:
        settings.base_url = normalize_base_url(args.base_url)
    if args.backend:
        settings.backend = args.backend
    if args.model:
        settings.model = args.model
    if args.mode:
        settings.permission_mode = args.mode
    if args.combat:
        settings.combat = True
    return settings


def write_utf8() -> None:
    """Have standard output and error write UTF-8, wherever they go.

    Sent to a file or a pipe on Windows, they use the ANSI code page, which
    has no ●, ⎿ or ✗: the first one stopped the program with
    UnicodeEncodeError, after the work but before anything was saved. A
    console already gets UTF-8, as does everything on Python 3.15 and later.

    Neither may refuse a character that UTF-8 has no bytes for, as one in a
    file's name (#395): standard output shows a ? for it. Standard error, when
    it is UTF-8 already, writes it as an escape.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower()
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure and encoding.replace("-", "").replace("_", "") != "utf8":
            reconfigure(encoding="utf-8", errors="replace")
        elif reconfigure and stream is sys.stdout:
            reconfigure(errors="replace")


PORTS = {"lemonade": DEFAULT_PORT, "ollama": OLLAMA_PORT}


def candidates(settings: Settings) -> list[tuple[str, str]]:
    """The (backend, URL) pairs to try, in order.

    Without a backend set, both are tried: on localhost first, then on the
    Windows host, Lemonade before Ollama at each.
    """
    backends = [settings.backend] if settings.backend else list(BACKENDS)
    if settings.base_url:
        return [(backend, settings.base_url) for backend in backends]
    urls = {backend: candidate_base_urls(PORTS[backend]) for backend in backends}
    longest = max(len(found) for found in urls.values())
    return [
        (backend, urls[backend][i])
        for i in range(longest)
        for backend in backends
        if i < len(urls[backend])
    ]


def make_client(
    backend: str,
    url: str,
    settings: Settings,
    transport: httpx.BaseTransport | None = None,
) -> ChatClient:
    if backend == "ollama":
        return OllamaClient(
            url,
            timeout=settings.request_timeout,
            transport=transport,
            debug_log=settings.debug_log,
            num_ctx=context_window(settings),
            keep_alive=settings.keep_alive,
        )
    client = LemonadeClient(
        url,
        timeout=settings.request_timeout,
        transport=transport,
        debug_log=settings.debug_log,
    )
    client.template_dir = settings.home / "chat-templates"
    return client


def connect(
    settings: Settings, transport: httpx.BaseTransport | None = None
) -> ChatClient:
    """Return a client for the first server that answers.

    settings.backend becomes the server found. When no model was chosen and
    that server is not Lemonade, the model becomes the server's default; so
    does the context budget, if none was chosen and the server has one.
    Whether a file's older pages are replaced is the server's choice too.
    """
    errors: list[str] = []
    tried: list[str] = []
    for backend, url in candidates(settings):
        client = make_client(backend, url, settings, transport)
        tried.append(client.name)
        try:
            client.health()
        except ServerError as exc:
            client.close()
            errors.append(str(exc))
            continue
        settings.backend = client.backend
        settings.replace_older_pages = client.replaces_older_pages
        if settings.model == DEFAULT_MODEL:
            settings.model = client.default_model
        if not settings.context_budget_set and client.default_context_budget:
            settings.context_budget = client.default_context_budget
            if isinstance(client, OllamaClient):  # made with the old window
                client.num_ctx = context_window(settings)
        return client
    names = " or ".join(dict.fromkeys(tried))
    message = f"Could not reach {names}.\n  " + "\n  ".join(errors)
    if is_wsl() and not settings.base_url and "Lemonade" in tried:
        message += "\n\n" + WSL_HINT
    raise ServerError(message)


def doctor(
    settings: Settings, ui: TerminalUI, transport: httpx.BaseTransport | None = None
) -> int:
    ui.info(watcher_status(settings))
    failed = 0
    try:
        reminders.pending(settings.reminders_path)
    except reminders.ReminderFileError as exc:
        ui.error(f"Reminders: {exc}")
        failed = 1
    servers = doctor_mcp(settings, ui)
    return max(failed, servers, check_server(settings, ui, transport))


def check_server(
    settings: Settings, ui: TerminalUI, transport: httpx.BaseTransport | None = None
) -> int:
    """The model server: does it answer, is the model there, does its window fit."""
    try:
        client = connect(settings, transport)
    except ServerError as exc:
        ui.error(str(exc))
        return 1
    with client:
        try:
            health = client.health()
            ui.info(f"{client.name} {health.get('version', '?')} at {client.base_url}")
            models = client.list_models()
        except ServerError as exc:
            ui.error(f"Could not list the models: {exc}")
            return 1
        if isinstance(client, LemonadeClient):
            npu = [m["id"] for m in models if str(m.get("id", "")).endswith("-NPU")]
            ui.info(f"Downloaded models: {len(models)} ({len(npu)} for the NPU)")
        else:
            ui.info(f"Downloaded models: {len(models)}")
        if not is_downloaded(settings.model, (m.get("id") for m in models)):
            ui.error(
                f"Model {settings.model} is not downloaded. Pull it with "
                f"`{client.pull_command(settings.model)}`, or pick one with --model."
            )
            return 1
        ui.info(f"Model {settings.model}: ready")
        failed = check_window(client, settings, ui)
        if not failed:
            check_prompt_limit(client, settings, ui)
        return failed


def check_window(client: ChatClient, settings: Settings, ui: TerminalUI) -> int:
    """Load the model as Hearth does and fail if its window is too small."""
    needed = context_window(settings)
    try:
        load_model(client, settings, ui)
    except ServerError as exc:
        ui.error(
            f"{client.name} could not load {settings.model} with a context window of "
            f"{needed:,} tokens: {exc}\nLower HEARTH_CONTEXT_BUDGET to ask for a "
            "smaller window."
        )
        return 1
    # A warning, not a failure: a model partly on the CPU still works.
    if warning := on_cpu_warning(client, settings):
        ui.warn(warning)
    window = context_length(client, settings.model, default=0)
    if not window:
        ui.info(
            f"Context window: {client.name} does not report it for {settings.model}, "
            "so Hearth assumes 32,768 tokens"
        )
        return 0
    if window >= needed:
        ui.info(f"Context window: {window:,} tokens (Hearth needs {needed:,})")
        return 0
    fix = (
        f"{client.name} loaded {settings.model} with a context window of {window:,} "
        f"tokens, but Hearth needs {needed:,}: HEARTH_CONTEXT_BUDGET "
        f"({settings.context_budget:,}) + HEARTH_MAX_TOKENS "
        f"({settings.max_tokens:,}) + {tool_tokens(settings) + CONTEXT_MARGIN:,} "
        "for the tool schemas and a margin.\n"
    )
    fits = window - settings.max_tokens - tool_tokens(settings) - CONTEXT_MARGIN
    if isinstance(client, LemonadeClient):
        fix += (
            f"Run `lemonade config set ctx_size={needed}` and `lemonade unload`, "
            "then `hearth --doctor` again."
        )
        if fits > 0:
            fix += f" Or set HEARTH_CONTEXT_BUDGET={fits} to fit this window."
    else:
        # Ollama gets the window Hearth asks for, up to the model's own limit.
        fix += f"That is as large as {settings.model} goes."
        if fits > 0:
            fix += (
                f" Set HEARTH_CONTEXT_BUDGET={fits} to fit it, or pick another model."
            )
    ui.error(fix)
    return 1


class FoundServers:
    """The MCP servers as doctor_mcp found them (agent.McpSource), for an agent
    that only counts what they take of a prompt: they are stopped by then."""

    version = 1

    def __init__(self, tools: dict[str, Tool], instructions: dict[str, str]) -> None:
        self._tools, self._instructions = tools, instructions

    @property
    def servers(self) -> list[str]:
        return list(
            {t.server: 0 for t in self._tools.values() if isinstance(t, McpTool)}
        )

    def list_tools(self, taken: Iterable[str] = ()) -> dict[str, Tool]:
        return self._tools

    def bring_back(self) -> None:
        pass  # the doctor tried each server once, and said what failed

    def take_notices(self) -> list[str]:
        return []

    def not_running(self, server: str) -> str | None:
        return None

    def instructions(self) -> dict[str, str]:
        return self._instructions

    def from_others(self) -> set[str]:
        return set()


def check_prompt_limit(client: ChatClient, settings: Settings, ui: TerminalUI) -> None:
    """Say how much of a request the loaded model's server reads, where it
    reads only the end of a long one (#380). A warning, not a failure, when
    that is little more than Hearth's tools and instructions: the model still
    answers, as gpt-oss-20b-NPU does on the benchmark. The MCP servers' tools
    are counted once doctor_mcp ran."""
    agent = Agent(
        client=client,
        settings=settings,
        policy=PermissionPolicy(mode=settings.permission_mode),
        cwd=Path.cwd(),
        mcp=settings.mcp_found,
    )
    agent.sync_mcp_tools()
    if note := prompt_limit_note(agent):
        ui.warn(note)
        return
    if not (limit := agent.prompt_limit):
        return
    ui.info(
        f"Prompt limit: {settings.model}'s server reads only the last {limit:,} "
        f"tokens of a request, so Hearth keeps about {agent.limit_budget or 0:,} "
        "of them for its instructions and the conversation (#380)"
    )


def load_model(
    client: ChatClient, settings: Settings, ui: TerminalUI, least: int = 0
) -> None:
    """Have the server load the model with room for Hearth's budget.

    Left to choose, Lemonade fits the window to the memory free at load time:
    31,535 tokens one day and 9,007 the next on the same machine. A model
    already loaded with enough room is left alone, as loading it again takes a
    while, unless it lacks the other options Hearth loads it with (a GGUF
    model's chat template, #349); then it keeps the bigger window. least: a
    window to ask for where Hearth's own need is smaller.
    """
    needed = max(context_window(settings), least)
    if isinstance(client, OllamaClient):
        # connect() set it before the MCP servers' tools were counted. Each
        # request asks for it, and Ollama loads the model again for another
        # window than it has, also when it is not loaded here (#396).
        client.num_ctx = needed
    try:
        window = client.loaded_window(settings.model)
        if window < needed or not client.loaded_as_hearth_loads(settings.model):
            needed = max(needed, window)
            ui.info(
                f"Loading {settings.model} with a context window of {needed:,} tokens…"
            )
            client.load(settings.model, needed)
    except OSError as exc:  # the client's only file here is the debug log
        raise ServerError(f"Could not write to {settings.debug_log}: {exc}") from exc


def on_cpu_warning(client: ChatClient, settings: Settings) -> str | None:
    """What to say when part of the loaded model runs on the CPU (#109).

    Ollama does that without a word when the model and its window do not fit
    in video memory. With 1.3 of gpt-oss:20b's 11.9 GiB on the CPU, an RTX
    4080 SUPER wrote 42.5 tokens a second instead of 114.9.
    """
    try:
        split = client.memory_split(settings.model)
    except ServerError:
        return None
    if split is None or split[1] >= split[0]:
        return None
    size, vram = split
    gib = 2**30
    if vram == 0:
        return (
            f"{settings.model} runs wholly on the CPU: {client.name} found no GPU "
            "with room for it. Replies will be slow."
        )
    return (
        f"{(size - vram) / gib:.1f} GiB of {settings.model}'s {size / gib:.1f} GiB "
        f"runs on the CPU, as it does not all fit in video memory, so replies "
        f"come more slowly (2.7 times on an RTX 4080 SUPER with 1.3 GiB there). "
        f"A smaller HEARTH_CONTEXT_BUDGET (now {settings.context_budget:,}) or a "
        "smaller model would fit."
    )


def is_downloaded(model: str, names: Iterable[Any]) -> bool:
    # Ollama names a model without a tag as its :latest.
    return not {model, f"{model}:latest"}.isdisjoint(names)


def not_there_note(client: ChatClient, model: str) -> str | None:
    """What to say when the server has no model of this name, with the names
    close to it; None when it has, or cannot list them."""
    try:
        names = [str(m.get("id")) for m in client.list_models()]
    except ServerError:
        return None
    if is_downloaded(model, names):
        return None
    by_lower = {name.lower(): name for name in names}
    close = difflib.get_close_matches(model.lower(), by_lower)
    meant = f" Did you mean {' or '.join(by_lower[c] for c in close)}?" if close else ""
    return (
        f"It is not downloaded.{meant} `{client.pull_command('NAME')}` downloads one."
    )


def stopped_note(model: str) -> str:
    """What to say when Ctrl-C stops a load. Lemonade holds one model, so model
    may be gone; a message would load it with a window that Lemonade chooses."""
    return (
        f"Stopped. Still on {model}. If the server has dropped it, "
        f"/model {model} loads it again."
    )


def load_or_warn(
    client: ChatClient, settings: Settings, ui: TerminalUI, least: int = 0
) -> int | None:
    """load_model, then return the window; if the load fails, carry on without.

    None when it failed and the server has no such model. The list is asked only
    then: Lemonade downloads a model it knows as it loads it.
    """
    try:
        load_model(client, settings, ui, least)
    except ServerError as exc:
        if note := not_there_note(client, settings.model):
            ui.error(f"Could not load {settings.model}: {exc}\n{note}")
            return None
        then = (
            "Each message asks for it again with that window."
            if isinstance(client, OllamaClient)
            else f"{client.name} will choose the window when the model loads."
        )
        ui.error(
            f"Could not load {settings.model} with a context window of "
            f"{max(context_window(settings), least):,} tokens: {exc}\n{then} "
            "`hearth --doctor` checks it."
        )
    else:
        if warning := on_cpu_warning(client, settings):
            ui.warn(warning)
    return context_length(client, settings.model)


def load_for_editors(client: ChatClient, settings: Settings, ui: TerminalUI) -> int:
    """load_or_warn for `hearth serve`, with the window the user set in Lemonade
    where that is bigger: an editor's own requests are not cut to the budget.

    It goes on whatever happens, as an editor may ask for another model. A name
    that ends in a carriage return, set by a script with Windows' line endings,
    can't even be asked for."""
    window, least = None, 0
    try:
        with contextlib.suppress(ServerError):  # load_or_warn says it
            least = client.set_window(settings.model)
        window = load_or_warn(client, settings, ui, least)
    except Exception as exc:  # noqa: BLE001
        ui.error(f"Could not load {settings.model!r}: {exc}")
    return window or context_length(client, settings.model)


def until_ctrl_c[T](call: Callable[[], T]) -> T:
    """What call gives, or KeyboardInterrupt as soon as Ctrl-C is pressed.

    On Windows it does not wake a wait for a server's answer: pressed while a
    model loads, it is seen once the model has loaded. So call runs on a
    thread of its own. Ctrl-C leaves that running, so this is only for a
    program that then ends.
    """
    result: concurrent.futures.Future[T] = concurrent.futures.Future()

    def run() -> None:
        try:
            result.set_result(call())
        except Exception as exc:  # noqa: BLE001 - raised where it is waited for
            result.set_exception(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(0.1)
    return result.result(0)


# MCP schemas past this many tokens get a warning at startup: on the NPU,
# every 1,000 tokens of schemas add about 2.5 s to every step.
SCHEMA_WARNING = 2000


def start_servers(
    config: McpConfig,
    home: Path,
    *,
    debug_log: Path | None = None,
    say: Callable[[str], None] = print,
    ask: Callable[[Any], Any] | None = None,
) -> tuple[Any | None, list[str]]:
    """Start the servers in the file: the bridge, or None, and notices.

    A bad entry, or a missing extra, is a notice and Hearth starts without
    those servers. ask: puts a question a server has in the middle of a call
    to the user (a `Form`; the answers by field, or None for no).
    """
    notices = list(config.errors)
    if not config.enabled:
        return None, notices
    if not extra_installed():
        names = ", ".join(s.name for s in config.enabled)
        notices.append(f"{INSTALL_HINT}. Started without {names}.")
        return None, notices
    from .mcp_client import McpBridge

    bridge = McpBridge(
        config,
        home,
        debug_log=debug_log,
        say=say,
        ask=ask,
    )
    bridge.start()
    notices += bridge.not_renewed()
    return bridge, notices


def open_mcp(
    settings: Settings, ui: TerminalUI, *, can_ask: bool = False
) -> McpSource | None:
    """Start the MCP servers in mcp.json, if any, and count their schemas.

    A bad entry, a server that does not start or a missing extra is a
    warning, and Hearth starts without it. can_ask: whether a user is there
    to answer a question a server has in the middle of a call.

    The chat, -p and `hearth serve` each call this once as they start, so what
    is wrong with memory.md's encoding is said here too (#417).
    """
    if note := memory.encoding_note(settings.memory_path):
        ui.warn(note)
    config = load_config(settings.mcp_config_path)
    if not config.servers and not config.errors:
        return None
    bridge, notices = start_servers(
        config,
        settings.home,
        debug_log=settings.debug_log,
        say=ui.info,
        ask=ui.ask_form if can_ask else None,
    )
    for notice in notices:
        ui.warn(notice)
    if bridge is None:
        return None
    for notice in bridge.take_notices():
        ui.warn(notice)
    own = default_tools(settings.search_url)
    theirs = bridge.list_tools(own)
    settings.schema_tokens = schema_tokens([*own.values(), *theirs.values()])
    added = schema_tokens(theirs.values()) if theirs else 0
    if added > SCHEMA_WARNING:
        per_server = _tokens_by_server(theirs.values())
        ui.warn(
            f"The MCP servers' tools take about {added:,} tokens of every request "
            f"({', '.join(f'{name} {count:,}' for name, count in per_server)}), "
            "which the model reads again on each step. A server's `tools` key "
            "in mcp.json offers only the tools you list."
        )
    return bridge


def _tokens_by_server(tools: Any) -> list[tuple[str, int]]:
    by_server: dict[str, list[Tool]] = {}
    for tool in tools:
        by_server.setdefault(tool.server, []).append(tool)
    return [(name, schema_tokens(group)) for name, group in by_server.items()]


def close_mcp(bridge: McpSource | None) -> None:
    if bridge is not None:
        close = getattr(bridge, "close", None)
        if close:
            close()


def _sync_in_a_command(agent: Agent) -> None:
    """Bring the MCP servers' tools up to date for a command. Ctrl+C ends only the
    wait for a server that is tried again (#391): the next message finds it."""
    with contextlib.suppress(KeyboardInterrupt):
        agent.sync_mcp_tools()


def show_mcp(agent: Agent, ui: TerminalUI) -> None:
    """/mcp: each entry in mcp.json, whether it runs, and its tools."""
    bridge = agent.mcp
    path = agent.settings.mcp_config_path
    _sync_in_a_command(agent)
    tools = [t for t in agent.tools.values() if isinstance(t, McpTool)]
    started = getattr(bridge, "servers", None) or {}
    for name, state in started.items():
        status = state.status + (f": {state.error}" if state.error else "")
        if state.status == "failed" and state.what_next:
            status += f" · {state.what_next}"
        ui.info(f"{_visible(name)} · {status} · {_visible(state.config.where())}")
        for tool in (t for t in tools if t.server == name):
            marks = [
                mark
                for mark, on in (
                    ("read-only", tool.read_only),
                    (_always_asks(tool), tool.always_ask),
                    ("drafts", tool.draft),
                    ("from others", tool.outside_text),
                )
                if on
            ]
            extra = f"  [{', '.join(marks)}]" if marks else ""
            ui.info(f"  {tool.name}{extra}")
    # The bridge has only what was started: the rest is in the file (#416).
    config = load_config(path)
    waiting = [server for server in config.enabled if server.name not in started]
    installed = not waiting or extra_installed()
    for server in config.servers:
        if server in waiting:
            why = "not started" + (": restart Hearth to start it" if installed else "")
            ui.info(f"{server.name} · {why} · {_visible(server.where())}")
        elif not server.enabled and server.name not in started:
            ui.info(f'{server.name} · off · "enabled": false')
    for error in config.errors:
        ui.error(error)
    if not installed:
        ui.info(f"{INSTALL_HINT}.")
    elif not started and not config.servers and not config.errors:
        ui.info(f"No MCP servers. List them in {path} (see the wiki's MCP page).")


def mcp_command(args: argparse.Namespace, settings: Settings, ui: TerminalUI) -> int:
    """`hearth mcp login NAME` and `hearth mcp logout NAME`."""
    if args.action not in ("login", "logout") or not args.server:
        ui.error("Use `hearth mcp login NAME` or `hearth mcp logout NAME`.")
        return 2
    config = load_config(settings.mcp_config_path)
    server = config.server(args.server)
    if server is None:
        for error in config.errors:
            ui.error(error)
        ui.error(f"There is no MCP server {args.server!r} in {config.path}.")
        return 1
    if server.auth != "oauth":
        ui.error(f'{server.name} does not sign in: its entry has no "auth": "oauth".')
        return 1
    if not extra_installed():
        ui.error(f"{INSTALL_HINT}.")
        return 1
    from .mcp_auth import LoginListener, TokenStore, usable_keyring
    from .mcp_client import McpBridge

    store = TokenStore(server, settings.home, keyring=usable_keyring())
    if args.action == "logout":
        try:
            found = store.logout()
        except OSError as exc:
            ui.error(f"Could not sign out of {server.name}: {exc}")
            return 1
        if found:
            ui.info(f"Signed out of {server.name}: its tokens are forgotten.")
        else:
            ui.info(f"{server.name} had no saved tokens.")
        return 0
    listener = LoginListener()
    # Starting includes the sign-in in the browser: at least six minutes.
    limit = max(server.start_timeout, 360.0)
    signing_in = dataclasses.replace(server, start_timeout=limit)
    single = type(config)(servers=[signing_in], path=config.path)
    bridge = McpBridge(single, settings.home, login=listener, say=ui.info)
    why = ""
    with bridge, contextlib.closing(listener):
        try:
            bridge.start()
        except KeyboardInterrupt:
            why = "you stopped it."
    # Closed first: from here on nothing can replace the saved sign-in.
    state = bridge.servers[server.name]
    if state.tokens is None or state.tokens.held:
        if state.status == "stopped":
            why = "it answered without a sign-in, and no tokens were saved."
        ui.error(f"Could not sign in to {server.name}: {why or state.error}")
        if store.read_tokens() is not None:
            ui.info("The sign-in saved before was kept.")
        return 1
    ui.info(
        f"Signed in to {server.name}: {len(state.tools)} tools. "
        f"Tokens are kept in {state.tokens.where()}."
    )
    for notice in bridge.take_notices():
        ui.warn(notice)
    return 0


def doctor_mcp(settings: Settings, ui: TerminalUI) -> int:
    """The extras, and each MCP server: does it start, its tools and their
    cost in tokens, and where its tokens are kept. 1 if a server failed."""
    import importlib.util

    documents = importlib.util.find_spec("pypdf") is not None
    # Voice can be installed and still not run: on Python 3.15, say.
    hint = voice.problem()
    talks = (
        "installed"
        if hint is None
        else "not installed"
        if hint == voice.INSTALL_HINT
        else "unavailable"
    )
    ui.info(
        f"Extras: mcp {'installed' if extra_installed() else 'not installed'}, "
        f"documents {'installed' if documents else 'not installed'}, "
        f"voice {talks}"
    )
    if hint is None:
        ui.info(voice.report(settings.home))
    elif hint != voice.INSTALL_HINT:
        ui.info(f"Voice: {hint}.")
    path = settings.mcp_config_path
    config = load_config(path)
    own = schema_tokens(default_tools(settings.search_url).values())
    if not config.servers and not config.errors:
        ui.info(f"MCP servers: none in {path}")
        ui.info(f"Tool schemas: about {own:,} tokens, all Hearth's own")
        return 0
    failed = bool(config.errors)
    for error in config.errors:
        ui.error(error)
    for server in config.servers:
        if not server.enabled:
            ui.info(f"MCP server {server.name}: not enabled")
    if not config.enabled:
        return int(failed)
    if not extra_installed():
        ui.error(f"{INSTALL_HINT}.")
        return 1
    from .mcp_client import McpBridge

    with McpBridge(config, settings.home, debug_log=settings.debug_log) as bridge:
        bridge.start()
        tools = bridge.list_tools(default_tools(settings.search_url))
        for name, state in bridge.servers.items():
            if state.status != "running":
                ui.error(f"MCP server {name}: {state.error}")
                failed = True
                continue
            mine = [
                t for t in tools.values() if isinstance(t, McpTool) and t.server == name
            ]
            ui.info(
                f"MCP server {name}: running, {len(mine)} tools offered, about "
                f"{schema_tokens(mine) if mine else 0:,} tokens"
            )
            if state.tokens is not None and state.tokens.read_tokens() is None:
                # A server may list its tools to anyone, and refuse a call.
                ui.warn(f"  not signed in: run `hearth mcp login {name}`")
            elif state.tokens is not None:
                ui.info(f"  tokens kept in {state.tokens.where()}")
                if why := state.not_renewed:  # it runs, but will refuse a call
                    ui.warn(f"  {why}")
            for tool in mine:
                hints = ", ".join(
                    f"{key}={value}"
                    for key, value in tool.annotations.items()
                    if key.endswith("Hint")
                )
                kind = (
                    "read-only"
                    if tool.read_only
                    else (_always_asks(tool) if tool.always_ask else "asks in ask mode")
                )
                if tool.draft:
                    kind += ", drafts"
                if tool.outside_text:
                    kind += ", from others"
                ui.info(
                    f"  {tool.name}: {kind}, ~{schema_tokens([tool])} tokens"
                    + (f" (server says {_visible(hints)})" if hints else "")
                )
        for notice in bridge.take_notices():
            ui.warn(notice)
        added = schema_tokens(tools.values()) if tools else 0
    # The window checked next is the one a real run asks for, with these.
    settings.schema_tokens = own + added
    # Typed, as mcp_found is not: mypy then sees what FoundServers lacks (#491).
    found: McpSource = FoundServers(tools, bridge.instructions())
    settings.mcp_found = found
    ui.info(
        f"Tool schemas: about {own + added:,} tokens ({own:,} Hearth's own, "
        f"{added:,} from MCP servers)"
    )
    return int(failed)


def serve(
    settings: Settings,
    ui: TerminalUI,
    host: str = SERVE_HOST,
    port: int = SERVE_PORT,
    transport: httpx.BaseTransport | None = None,
    cwd: Path | None = None,
) -> int:
    """Load the model as the chat does, then run the OpenAI-compatible server
    until Ctrl-C."""
    if cwd is not None and not cwd.is_dir():
        ui.error(f"{cwd} is not a folder.")
        return 1
    try:
        client = connect(settings, transport)
    except ServerError as exc:
        ui.error(str(exc))
        return 1
    # Before the model loads: their tools' schemas count towards its window.
    bridge = open_mcp(settings, ui)
    with client, contextlib.ExitStack() as stack:
        stack.callback(close_mcp, bridge)
        try:
            server = ProxyServer(
                (host, port),
                client,
                settings,
                log=ui.info,
                cwd=cwd,
                mcp=bridge,
            )
        except OSError as exc:
            ui.error(f"Cannot listen on {host}:{port}: {exc.strerror or exc}")
            return 1
        with server:
            # It listens by now, so a port that is taken is found before the
            # load, and a request sent during the load waits and is answered
            # after it. Passed on at once, it could have Lemonade load the
            # model first, with a window of its own choice (#396).
            try:
                server.context_tokens = until_ctrl_c(
                    lambda: load_for_editors(client, settings, ui)
                )
            except KeyboardInterrupt:
                ui.info("Stopped.")
                return 0
            permissions = server.agent_mode
            if permissions == "readonly":
                permissions += " (--mode auto lets it change files and run commands)"
            ui.info(
                f"Hearth {__version__} · serving {client.name} at {client.base_url}\n"
                f"Chat Completions URL: {server.url}/chat/completions\n"
                f"Models: {settings.model} by default, and {AGENT_MODEL} for "
                "Hearth's own agent\n"
                f"{AGENT_MODEL} works in {server.cwd} · permissions: {permissions}\n"
                "Ctrl-C to stop"
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                ui.info("")
    return 0


# Saved conversations that /sessions, /resume and --resume list.
SESSIONS_SHOWN = 20


class Recorder:
    """Saves the conversation after every turn, when saving is on (#161)."""

    def __init__(self, agent: Agent, ui: TerminalUI, enabled: bool = True) -> None:
        self.agent, self.ui, self.enabled = agent, ui, enabled
        self._warned = False
        self.start()

    def start(self) -> None:
        """Save to a new file from now on, as for a new conversation."""
        cwd = self.agent.cwd
        # hearth -c cannot be run in a folder that is gone by now.
        if not os.path.isdir(cwd):
            cwd = self.agent.ctx.cwd
        self.session = sessions.Session(cwd=cwd)

    def save(self) -> None:
        agent, session = self.agent, self.session
        if not self.enabled or not agent.messages:
            return
        session.messages = agent.messages
        session.todos = agent.ctx.todos
        session.short_ids = agent.ctx.short_ids.saved()
        session.working = agent.ctx.cwd
        session.model = agent.settings.model
        session.backend = agent.settings.backend or ""
        session.outside_from, session.outside_saved = agent.outside_from, True
        folder = agent.settings.sessions_path
        before = session.path
        try:
            sessions.save(session, folder)
        except OSError as exc:
            if not self._warned:  # once: the next turn would fail the same way
                self._warned = True
                self.ui.warn(
                    f"Could not save the conversation in {folder}: "
                    f"{exc.strerror or exc}"
                )
        if before not in (None, session.path):  # (#393)
            self.ui.warn(
                "This conversation was also continued in another Hearth, so this "
                "one is now saved separately. hearth --resume lists both."
            )


def _when(session: sessions.Session) -> str:
    return (session.updated or session.started).astimezone().strftime("%Y-%m-%d %H:%M")


def _folder(path: Path) -> str:
    home = Path.home()
    shown = f"~{os.sep}{path.relative_to(home)}" if path.is_relative_to(home) else path
    return _visible(str(shown))


def _turns(session: sessions.Session) -> str:
    turns = session.turns(is_turn_start)
    return f"{turns} turn{'' if turns == 1 else 's'}"


def saved_sessions(settings: Settings, ui: TerminalUI) -> list[sessions.Session]:
    """The saved conversations, the last saved first; a broken file is named."""
    found, broken = sessions.recent(settings.sessions_path)
    for exc in broken:
        ui.warn(str(exc))
    return found


def list_sessions(
    settings: Settings, ui: TerminalUI, found: list[sessions.Session] | None = None
) -> list[sessions.Session]:
    """/sessions: the newest saved conversations, numbered for /resume."""
    if found is None:
        found = saved_sessions(settings, ui)
    shown = found[:SESSIONS_SHOWN]
    if not shown:
        ui.info(f"No conversations are saved yet ({settings.sessions_path}).")
    else:
        width = len(str(len(shown)))
        ui.info(
            "\n".join(
                f"  {n:>{width}}. {_when(s)}  {_folder(s.cwd)}  "
                f"{_visible(s.title) or '(no title)'}  ({_turns(s)})"
                for n, s in enumerate(shown, 1)
            )
        )
    if not settings.save_sessions:
        ui.info("HEARTH_SAVE_SESSIONS is off, so new conversations are not saved.")
    return shown


def typed_number(text: str) -> int | None:
    """The number typed after a command, or None when it is not one."""
    try:
        return int(text) if text.isdecimal() else None
    except ValueError:  # past the 4300 digits that Python reads
        return None


def choose_session(
    settings: Settings, ui: TerminalUI, arg: str = ""
) -> sessions.Session | None:
    """--resume and /resume: list the saved conversations and ask which.

    arg: the number already given, as in `/resume 2`.
    """
    found = saved_sessions(settings, ui)
    shown = found[:SESSIONS_SHOWN] if arg else list_sessions(settings, ui, found)
    if not shown:
        if arg:
            ui.info(f"No conversations are saved yet ({settings.sessions_path}).")
        return None
    if not arg:
        try:
            arg = input("Which one? Its number, or Enter for none: ").strip()
        except (EOFError, KeyboardInterrupt):
            ui.info("")
            return None
        if not arg:
            return None
    number = typed_number(arg)
    if number is None or not 1 <= number <= len(shown):
        ui.error(
            f"Give the number of a conversation, 1 to {len(shown)}, as /sessions "
            "lists them: /resume 1"
        )
        return None
    return shown[number - 1]


def newest_here(
    settings: Settings, folder: Path, ui: TerminalUI
) -> sessions.Session | None:
    """--continue: the conversation saved last of those started in folder."""
    found = saved_sessions(settings, ui)
    return next((s for s in found if sessions.same_folder(s.cwd, folder)), None)


def resume(
    agent: Agent, session: sessions.Session, recorder: Recorder, ui: TerminalUI
) -> bool:
    """Go on with a saved conversation; False when it cannot be.

    The paths in it are relative to the folder it was in, so Hearth works
    there again: a conversation from another folder moves Hearth to that
    folder, and one whose folder is gone is not resumed. Its messages go
    through the same trimming as any others on the next turn, so a long one
    fits the budget; the per-turn state starts fresh, as on every turn.
    """
    folder = next(
        (f for f in (session.working, session.cwd) if f is not None and f.is_dir()),
        None,
    )
    if folder is None:
        ui.error(
            f"That conversation was in {_visible(str(session.cwd))}, which is no "
            "longer there, so it was not resumed."
        )
        return False
    folder = folder.resolve()
    # The servers have started, so a file saved before #339 can be read for
    # calls to their tools that read someone else's text. A damaged file can
    # fail here, so the chat still has the conversation it had (#526).
    _sync_in_a_command(agent)
    outside_from = session.outside(
        lambda messages: outside_source(messages, agent.tools)
    )
    title = _visible(session.title) or "(no title)"
    resumed = f"Resumed “{title}”: {_turns(session)}, saved {_when(session)}."
    if not sessions.same_folder(folder, agent.ctx.cwd):
        ui.notice(
            f"That conversation was in {_visible(str(folder))}, so Hearth works "
            "there now."
        )
    agent.reset()
    agent.messages.extend(session.messages)
    agent.outside_from = outside_from
    agent.ctx.todos = list(session.todos)
    agent.ctx.short_ids.load(session.short_ids)
    # The project's instructions are read from agent.cwd: not from the folder
    # a cd had led to (#496), also when the one it started in is gone.
    agent.cwd, agent.ctx.cwd = session.cwd, folder
    recorder.session = session
    ui.info(resumed)
    if session.model and session.model != agent.settings.model:
        ui.info(f"It was with {session.model}; it goes on with {agent.settings.model}.")
    if session.todos:
        ui.info(format_todos(agent.ctx.todos))
    return True


SWITCH = "/model NAME switches."


def attach_image(
    path: Path,
    agent: Agent,
    client: ChatClient,
    pending: list[dict[str, Any]],
    switch: str = SWITCH,
) -> str:
    """Attach the image at path to the next message; the line saying so, or
    an ImageError saying why not. switch: how to change models, for that."""
    if not agent.reads_images:
        readers = image_readers(client)
        raise ImageError(
            f"{agent.settings.model} does not read images, so {path.name} was "
            "not attached. "
            + (
                f"Models here that do: {', '.join(readers)}. {switch}"
                if readers
                else f"None of the models {client.name} has downloaded do."
            )
        )
    image = read_image(path)
    if image["type"] == "image/webp":  # for no other is the server asked
        model = agent.settings.model
        refuse_webp(image, model, _entry(client, model))
    if over := over_half([*pending, image], agent.image_budget):
        raise ImageError(
            f"{describe(image)} was not attached: with the images already "
            f"attached that is {over}. Send those first."
        )
    pending.append(image)
    return f"Attached {describe(image)}."


def image_command(
    arg: str,
    agent: Agent,
    client: ChatClient,
    ui: TerminalUI,
    pending: list[dict[str, Any]],
) -> str | None:
    """/image PATH [question]. Returns the question, to send now with the
    images attached, or None to wait for the next message."""
    if arg == "clear":
        pending.clear()
        ui.info("No images are attached now.")
        return None
    word, question = split_path(arg)
    if not word:
        if pending:
            ui.info(
                "Attached for your next message: "
                + ", ".join(describe(image) for image in pending)
            )
        else:
            ui.info("Usage: /image PATH [question]")
        return None
    try:
        path = as_path(word, agent.ctx.cwd, wsl=is_wsl())
        ui.info(attach_image(path, agent, client, pending))
    except ImageError as exc:
        ui.error(str(exc))
        return None
    except (OSError, RuntimeError, ValueError) as exc:
        ui.error(f"Could not attach {word}: {exc}")
        return None
    if not question:
        ui.info("It goes with your next message.")
    return question or None


def attach_named(
    text: str,
    agent: Agent,
    client: ChatClient,
    ui: TerminalUI,
    pending: list[dict[str, Any]],
    switch: str = SWITCH,
) -> None:
    """Attach the images a message names, such as a file dragged into the
    prompt. One that cannot be attached stays a path in the text: the
    message may be about the file and not its picture, so it is still sent."""
    for path in image_paths(text, agent.ctx.cwd, wsl=is_wsl()):
        if any(image["path"] == str(path) for image in pending):
            continue
        try:
            ui.info(attach_image(path, agent, client, pending, switch))
        except ImageError as exc:
            ui.warn(f"{exc} The message goes without it.")
    attached = [Path(image["path"]) for image in pending]
    for name in images_elsewhere(text, agent.ctx.cwd):
        if as_path(name, agent.ctx.cwd) in attached:
            continue
        ui.warn(
            f"{name} is on another computer, so it was not opened."
            # `hearth -p` has no commands.
            + (" In a chat, /image PATH attaches it." if agent.reads_images else "")
        )


def handle_command(
    line: str,
    agent: Agent,
    client: ChatClient,
    ui: TerminalUI,
    recorder: Recorder | None = None,
) -> bool:
    """Run a /command. Returns False when the user wants to quit."""
    command, _, arg = line[1:].partition(" ")
    arg = arg.strip()
    if command in {"exit", "quit", "q"}:
        return False
    if command == "help":
        ui.info(HELP)
    elif command == "reset":
        agent.reset()
        if recorder:
            recorder.start()
        ui.info("Started a new conversation.")
    elif command == "sessions":
        list_sessions(agent.settings, ui)
    elif command == "resume":
        if recorder is None:
            ui.error("Saved conversations cannot be resumed here.")
        elif chosen := choose_session(agent.settings, ui, arg):
            before = agent.cwd
            resumed = resume(agent, chosen, recorder, ui)
            # Another folder may have another HEARTH.md.
            if resumed and agent.cwd != before:
                if note := prompt_limit_note(agent):
                    ui.info(note)
    elif command == "models":
        try:
            models = client.list_models()
        except ServerError as exc:
            ui.error(str(exc))
            return True
        for model in models:
            mark = "*" if model.get("id") == agent.settings.model else " "
            named = [str(label) for label in model.get("labels", [])]
            if _reads(model) and "vision" not in (s.lower() for s in named):
                named.append("vision")
            labels = ", ".join(named)
            ui.info(f" {mark} {model.get('id')}  [{model.get('recipe', '')}] {labels}")
    elif command == "model":
        if not arg:
            ui.info(f"Current model: {agent.settings.model}")
        else:
            old, agent.settings.model = agent.settings.model, arg
            try:
                window = load_or_warn(client, agent.settings, ui)
            except KeyboardInterrupt:
                agent.settings.model = old
                ui.info(stopped_note(old))
                return True
            except Exception:
                agent.settings.model = old
                raise
            if window is None:
                agent.settings.model = old
                ui.info(f"Still on {old}.")
                return True
            agent.context_tokens = window
            agent.reads_images = reads_images(client, arg) is not False
            ui.info(f"Switched to {arg}.")
            if note := small_window_note(agent):
                ui.info(note)
            if note := prompt_limit_note(agent):
                ui.info(note)
    elif command == "mode":
        try:
            agent.policy.set_mode(arg)
            agent.settings.permission_mode = arg
            ui.info(f"Permission mode: {arg}")
        except ValueError as exc:
            ui.error(str(exc))
    elif command == "combat":
        toggle_combat(arg, agent, ui)
    elif command == "mcp":
        show_mcp(agent, ui)
    elif command == "todos":
        ui.info(format_todos(agent.ctx.todos))
    elif command == "memory" and arg == "edit":
        edit_memory(agent.settings.memory_path, ui)
    elif command == "memory":
        show_memory(agent.settings.memory_path, ui)
    elif command == "forget":
        forget_fact(arg, agent.settings.memory_path, ui)
    elif command == "reminders":
        reminders_command(arg, agent.settings.reminders_path, ui)
    else:
        ui.error(f"Unknown command /{command}. Type /help.")
    return True


def toggle_combat(arg: str, agent: Agent, ui: TerminalUI) -> None:
    """/combat: combat mode on if it is off, and off if it is on."""
    if arg:
        ui.error(
            "/combat turns combat mode on, or off again: it takes nothing after it."
        )
        return
    agent.settings.combat = not agent.settings.combat
    if agent.settings.combat:
        ui.info("Combat mode is on: expect swearing and roasts. /combat turns it off.")
    else:
        ui.info("Combat mode is off.")


def reminders_command(arg: str, path: Path, ui: TerminalUI) -> None:
    """/reminders lists them; /reminders cancel N removes reminder N."""
    word, _, typed = arg.partition(" ")
    number = typed_number(typed.strip().lstrip("#"))
    try:
        if not arg:
            found = reminders.pending(path)
            ui.info(list_reminders(found, reminders.now()))
            if found:
                ui.info("/reminders cancel N removes reminder N.")
        elif word == "cancel" and number is not None:
            gone = reminders.cancel(path, number)
            if gone is None:
                ui.error(
                    f"There is no reminder {typed.strip()}. /reminders lists them."
                )
            else:
                ui.info(f"Cancelled reminder {gone.id}{repeats(gone)}: {gone.text}")
        else:
            ui.error("Type /reminders to list them, or /reminders cancel N.")
    except reminders.ReminderFileError as exc:
        ui.error(str(exc))


def show_due(path: Path, ui: TerminalUI) -> None:
    """Show the reminders that have come due, and take them out of the file:
    at startup, those that came due while Hearth was closed (or the watcher
    was not running), and after each turn, those that came due during it."""
    try:
        reminders.show_due(path, lambda text: ui.warn(f"Reminder: {text}"))
    except reminders.ReminderFileError as exc:
        ui.error(f"Reminders: {exc}")


def watcher_status(settings: Settings) -> str:
    """One line for --doctor: whether `hearth reminders --watch` is running."""
    at = reminders.now()
    if reminders.watcher_running(settings.home, at):
        return "Reminder watcher: running"
    try:
        waiting = len(reminders.pending(settings.reminders_path))
    except reminders.ReminderFileError:
        waiting = 0
    line = "Reminder watcher: not running, so reminders show only in a chat"
    if waiting:
        line += f" ({waiting} set)"
    return (
        line + ": in the terminal, or with hearth-agent in VS Code. "
        "`hearth reminders --watch` starts it; the wiki says how at login."
    )


def deliver(
    path: Path,
    taken: list[reminders.Reminder],
    at: datetime,
    show: Callable[[str], str | None],
    ui: TerminalUI,
) -> None:
    """Show the reminders the watcher has taken out of the file. One it could
    not show goes back for the next session, and so does every one not yet
    shown when something stops it (Ctrl-C during a notification): taken out
    of the file, a reminder that is neither shown nor put back is lost."""
    left = list(taken)
    try:
        while left:
            reminder = left[0]
            text = reminders.announcement(reminder, at)
            ui.info(f"[{at:%H:%M}] {text}")
            why = show(text)
            left.pop(0)
            if why is not None:
                ui.warn(
                    f"Could not show a notification: {why}. The next session "
                    "will show this reminder."
                )
                give_back(path, [reminder], ui)
    finally:
        give_back(path, left, ui)


def give_back(path: Path, taken: list[reminders.Reminder], ui: TerminalUI) -> None:
    """Put reminders back for the next session, each on its own, so that one
    that cannot be written back does not keep the others out."""
    for reminder in taken:
        try:
            reminders.give_back(path, reminder)
        except reminders.ReminderFileError as exc:
            # A repeat's next time is in the file already.
            lost = "was not shown this time" if reminder.repeat else "is lost"
            ui.error(f"Reminder {reminder.id} ({reminder.text}) {lost}: {exc}")


def watch_reminders(
    settings: Settings,
    ui: TerminalUI,
    *,
    show: Callable[[str], str | None] = notify.notify,
    sleep: Callable[[float], None] = time.sleep,
    rounds: int | None = None,
) -> int:
    """`hearth reminders --watch`: sleep until a reminder is due, then show it
    as a desktop notification. No model is involved. rounds: for the tests."""
    path, home = settings.reminders_path, settings.home
    ui.info(f"Watching {path} for reminders. Ctrl-C stops.")
    done = 0
    try:
        while rounds is None or done < rounds:
            done += 1
            wait = reminders.WATCH_SLEEP
            try:
                at = reminders.now()
                reminders.beat(home, at)
                deliver(path, reminders.take_due(path, at, watcher=True), at,
                        show, ui)  # fmt: skip
                if upcoming := reminders.next_for_watcher(path):
                    ahead = (upcoming - reminders.now()).total_seconds()
                    wait = min(wait, max(ahead, 0.5))
            except (reminders.ReminderFileError, OSError) as exc:
                ui.error(str(exc))
            sleep(wait)
    except KeyboardInterrupt:
        ui.info("")
    finally:
        reminders.stop_beating(home)
    return 0


def show_memory(path: Path, ui: TerminalUI) -> None:
    """/memory: the facts, numbered for /forget, and the file they are in.

    The file is read as UTF-8, which remember writes. The system's own
    encoding is another on Windows, where a fact with an Á ended the
    session (#91).
    """
    facts = memory.read_facts(path)
    if not facts:
        ui.info(f"Nothing remembered yet ({path}).")
        return
    width = len(str(len(facts)))
    listed = [f"  {n:>{width}}. {memory.shown(f)}" for n, f in enumerate(facts, 1)]
    ui.info(
        "\n".join([f"Remembered in {path}:", *listed])
        + "\n/forget N removes fact N, and /memory edit opens the file in your editor."
    )
    if note := past_limit_note(path):
        ui.warn(f"{note} Make room with /forget N or /memory edit.")


def past_limit_note(path: Path) -> str | None:
    """What to say when the oldest facts no longer fit in the system prompt.

    Only the newest MEMORY_LIMIT characters go in. The oldest facts, which
    may be the most lasting ones (a name, an editor), used to drop out
    without a word (#164).
    """
    _, left_out = memory.for_prompt(path)
    if not left_out:
        return None
    oldest = "fact 1" if left_out == 1 else f"facts 1 to {left_out}"
    return (
        f"{path.name} is past {memory.MEMORY_LIMIT:,} characters, so the model no "
        f"longer sees {oldest}, the oldest."
    )


def forget_fact(arg: str, path: Path, ui: TerminalUI) -> None:
    """/forget N: remove the fact that /memory numbers N."""
    facts = memory.read_facts(path)
    if not facts:
        ui.info(f"Nothing remembered yet ({path}).")
        return
    number = typed_number(arg)
    if number is None or not 1 <= number <= len(facts):
        ui.error(
            f"Give the number of a fact, 1 to {len(facts)}, as /memory lists "
            "them: /forget 1"
        )
        return
    try:
        [gone] = memory.remove(path, [number - 1])
    except memory.NotUtf8 as exc:
        ui.error(str(exc))
    except OSError as exc:
        ui.error(f"Could not write {path}: {exc.strerror or exc}")
    else:
        ui.info(f"Forgot: {memory.shown(gone)}")


def editor_command(windows: bool = os.name == "nt") -> list[str] | None:
    """The user's editor as a command: $VISUAL, $EDITOR, or one that is there.

    The program is given by its whole path where it is found. Windows starts
    a program by a bare name only when it is an .exe, and VS Code's `code` is
    code.cmd: `EDITOR=code --wait` could not be started.
    """
    for name in ("VISUAL", "EDITOR"):
        value = os.environ.get(name, "").strip()
        if not value:
            continue
        # A program's path may hold spaces: C:\Program Files\...\notepad++.exe.
        if found := shutil.which(value):
            return [found]
        try:  # with options, as in `code --wait`
            words = shlex.split(value, posix=not windows)
        except ValueError:
            return [value]
        if windows:
            words = [word.strip('"') for word in words]
        return [shutil.which(words[0]) or words[0], *words[1:]]
    if windows:
        return ["notepad"]
    return next(([name] for name in ("nano", "vi") if shutil.which(name)), None)


def edit_memory(path: Path, ui: TerminalUI) -> None:
    """/memory edit: open the file in the user's editor, and wait for it."""
    command = editor_command()
    if command is None:
        ui.error(f"No editor was found. Set EDITOR to yours, or open {path} yourself.")
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()  # Notepad asks whether to create a file that is not there
        subprocess.run([*command, str(path)], check=False, env=users_environment())
    except OSError as exc:
        ui.error(f"Could not open {path} with {command[0]}: {exc.strerror or exc}")
        return
    except KeyboardInterrupt:
        ui.info("")
    count = len(memory.read_facts(path))
    ui.info(f"{path.name} holds {count} fact{'' if count == 1 else 's'}.")
    if note := past_limit_note(path):
        ui.warn(f"{note} Make room with /forget N or /memory edit.")


def _setup_readline(history: Path) -> bool:
    """Load the line editor, and the history. Returns whether the prompt's
    colour codes are to be marked for it (for_line_editor): with GNU
    readline or libedit, not with none or with pyreadline3 on Windows,
    where the marks were not tried."""
    try:
        if sys.platform == "win32":
            # typeshed declares readline's functions only off Windows, so
            # mypy run there finds none, though pyreadline3 has them (#215).
            import importlib

            readline: Any = importlib.import_module("readline")
        else:
            import readline
    except ImportError:  # pragma: no cover - Windows without pyreadline
        return False
    history.parent.mkdir(parents=True, exist_ok=True)
    try:
        readline.read_history_file(history)
    except OSError:
        pass  # no history yet
    readline.set_history_length(1000)
    import atexit

    atexit.register(readline.write_history_file, history)
    return sys.platform != "win32"


# A colour or style code, such as Style.bold's.
_STYLE_CODE = re.compile(r"\x1b\[[0-9;]*m")


def for_line_editor(prompt: str) -> str:
    """The prompt with each colour code between \\001 and \\002, which tell
    the line editor that it takes no room on screen.

    Unmarked, libedit counts each character of a code as a column: the
    eight of the prompt's bold and reset put its cursor eight columns right
    of where it was. A backspace cleared the line from there, so the letter
    it took out stayed on screen, and what was typed next came after a gap
    (#231). GNU readline's manual asks for the marks too, though in the
    same tries it stepped back a column at a time and drew the line right.

    Two things libedit does that the REPL's prompts allow for (tried on a
    pseudo-terminal, as Python 3.13 from uv has it):

    - It counts a newline in the prompt as a column too, so the blank line
      before the prompt is written on its own.
    - It leaves out a marked code at the very end of the prompt. The reset
      would not be sent, and what is typed would be bold, so each prompt
      ends with a space after its codes.
    """
    return _STYLE_CODE.sub(lambda code: f"\001{code[0]}\002", prompt)


def lines_waiting(windows: bool = os.name == "nt") -> bool:
    """Whether more input is there already: lines pasted together, not typed.

    A paste of five lines arrived as five lines, each sent as a turn of its
    own, and a permission prompt in the first turn took the second line for
    its answer (#162). Nobody types a line within PASTE_WAIT of the one
    before, so a line that is there by then came in the same paste.

    Tried on Linux with GNU readline, with libedit and with no line editor.
    select does not take the Windows console, so there the console is asked
    for keys it holds that are not read yet (#188). Tried in a console window
    and through a pseudo console, as Windows Terminal pastes, with no line
    editor; not with pyreadline3. Input that is piped in is left as it is, a
    line to a turn.
    """
    try:
        if not sys.stdin.isatty():
            return False
        if windows:
            return keys_waiting(console_key_waiting)
        return bool(select.select([sys.stdin], [], [], PASTE_WAIT)[0])
    except (OSError, ValueError, AttributeError):  # closed, or not a real file
        return False


def keys_waiting(hit: Callable[[], bool], wait: float = PASTE_WAIT) -> bool:
    """Whether hit() says a key is waiting, asked until wait seconds are up.

    select waits for input itself; the console's check only looks once, and
    the rest of a paste may still be on its way.
    """
    end = time.monotonic() + wait
    while not hit():
        if time.monotonic() >= end:
            return False
        time.sleep(0.005)
    return True


def console_key_waiting() -> bool:
    """Whether the Windows console holds a key press not read yet.

    The console reads a line when Enter comes, and leaves the rest of a paste
    in its input for the next read (#188).
    """
    if sys.platform != "win32":
        return False
    import msvcrt

    return msvcrt.kbhit()


def console_line(text: str) -> str:
    """Text as one line to type into the console. Each run of white space,
    newlines and tabs too, is one space, and what can't be shown, such as an
    escape, is left out: typed, those would be keys."""
    return "".join(c for c in " ".join(text.split()) if c.isprintable())


def type_into_console(keys: str) -> bool:
    """Put keys in the Windows console's input, as if typed, for the next
    line read to take; \\r is Enter. Whether they all went in: off Windows,
    or with standard input a pipe or a file, nothing is typed.

    The console keeps each line it reads in a history that Up goes through,
    and has no call to add one, so the words heard and not sent are typed in
    and read (#168). Tried in a console window, in one with no window, in
    Windows Terminal and through Windows' own pseudo console, with emoji
    (two UTF-16 units each) and lines of 30,000 characters.
    """
    if sys.platform != "win32":
        return False
    import ctypes.wintypes
    import msvcrt

    try:
        handle = ctypes.wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno()))
    except (OSError, ValueError, AttributeError):  # closed, or not a real file
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    if not kernel32.GetConsoleMode(handle, ctypes.byref(ctypes.wintypes.DWORD())):
        return False  # a pipe or a file

    class Key(ctypes.Structure):  # KEY_EVENT_RECORD
        _fields_ = [
            ("down", ctypes.wintypes.BOOL),
            ("repeat", ctypes.wintypes.WORD),
            ("key", ctypes.wintypes.WORD),
            ("scan", ctypes.wintypes.WORD),
            ("char", ctypes.wintypes.WORD),  # one UTF-16 unit
            ("state", ctypes.wintypes.DWORD),
        ]

    class Record(ctypes.Structure):  # INPUT_RECORD, holding a key
        _fields_ = [("kind", ctypes.wintypes.WORD), ("key", Key)]

    presses = [
        Record(1, Key(down, 1, 0x0D if unit == 13 else 0, 0, unit, 0))  # 1: a key
        for unit in memoryview(keys.encode("utf-16-le")).cast("H")
        for down in (True, False)
    ]
    records = (Record * len(presses))(*presses)
    written = ctypes.wintypes.DWORD()
    typed = kernel32.WriteConsoleInputW(
        handle, records, len(presses), ctypes.byref(written)
    )
    return bool(typed) and written.value == len(presses)


def clear_console_input() -> None:
    """Throw away the keys in the Windows console's input that no read has
    taken yet. Off Windows, or with standard input not a console, nothing
    happens."""
    if sys.platform != "win32":
        return
    import ctypes.wintypes
    import msvcrt

    try:
        handle = ctypes.wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno()))
    except (OSError, ValueError, AttributeError):  # closed, or not a real file
        return
    ctypes.WinDLL("kernel32").FlushConsoleInputBuffer(handle)  # fails off a console


def stdin_is_terminal() -> bool:
    """Whether standard input is a terminal, where someone can type."""
    try:
        return sys.stdin.isatty()
    except (OSError, ValueError, AttributeError):  # closed, or none at all
        return False


def read_message(
    prompt: str, more: str = "", waiting: Callable[[], bool] | None = None
) -> tuple[str, bool]:
    """Read one message, and say whether it was one line as typed.

    Each line used to be a turn, so a message could not have a second line
    (#162). Three ways to give it one:

    - A line that is only `\"\"\"` opens a block, which runs to the next such
      line. Pasted code may hold a docstring, so an indented `\"\"\"`, or one
      with more of a paste waiting behind it, is part of the text.
    - Lines that are waiting when a line arrives were pasted with it, and
      are kept as they are.
    - A typed line that ends in a backslash goes on in the next line.

    more: the prompt for the lines after the first. waiting: lines_waiting,
    or a stand-in for it. Raises EOFError when the input ends before a
    message starts. When it ends inside one, what there is of it is the
    message.
    """
    waiting = waiting or lines_waiting
    first = input(prompt)
    block = first.strip() == BLOCK
    lines = [] if block else [first]
    try:
        while True:
            if block:
                line = input(more)
                if line.rstrip() == BLOCK and not waiting():
                    break
                lines.append(line)
            elif waiting():
                lines.append(input(""))
            elif lines[-1].endswith("\\"):
                lines[-1] = lines[-1][:-1]
                lines.append(input(more))
            else:
                break
    except EOFError:
        pass  # the input ended: the message is what there is of it
    return "\n".join(lines), len(lines) == 1 and not block


def damaged_utf8(line: bytes, exc: UnicodeDecodeError) -> bool:
    """Whether a line that is not UTF-8, for the reason in exc, was UTF-8 before
    something cut a character in two, as `head -c 6000 log.txt` can.

    It was when the input ends inside a character, with a whole one beyond
    ASCII before it. Any other bad byte needs ten of those in its line: in a
    code page such as cp936, a few characters in a row can look like UTF-8.
    """
    text = line.decode(errors="ignore")
    whole = len(text) - len(text.encode("ascii", errors="ignore"))
    bad = len(line) - len(text.encode())
    cut = exc.reason == "unexpected end of data"
    return whole >= (1 if cut else 10 * bad)


def decode_line(line: bytes, errors: str, windows: bool = os.name == "nt") -> str:
    """One line of what is piped to Hearth: UTF-8, or on Windows the system's
    code page when it is not that, as `type notes.txt | hearth` sends a file.

    The whole line is read in the one or the other, not each byte: in a code
    page such as cp932 a character has two. Elsewhere errors says what
    becomes of a byte that is not UTF-8.
    """
    try:
        return line.decode()
    except UnicodeDecodeError as exc:
        if windows:
            encoding = "utf-8" if damaged_utf8(line, exc) else locale.getencoding()
            return line.decode(encoding, errors="replace")
        return line.decode(errors=errors)


class PipedDecoder(codecs.BufferedIncrementalDecoder):
    """What is piped to Hearth, as text: UTF-8, with or without a byte order
    mark, or UTF-16 when it starts with that mark, as a file written by
    Windows PowerShell does. A line that is not UTF-8 is decode_line's.

    Python reads a pipe in the system's code page on Windows, so `Résumé`
    reached the model as `RÃ©sumÃ©` (#401). Which encoding it is shows in the
    first bytes, and this looks at them when they are read for the first
    line. Read at startup, they could be waited for in vain: a program may
    wait for the prompt before it writes, or never write.
    """

    started = False
    utf16: codecs.IncrementalDecoder | None = None

    def _buffer_decode(self, input: Any, errors: str, final: bool) -> tuple[str, int]:
        """The text of the whole lines in input, and how many bytes they are.
        The rest comes again, in front of what is read next."""
        if not self.started and input[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
            self.started = True
            # Python's own, which takes the mark off and keeps half a character
            # until the rest of it comes.
            self.utf16 = codecs.getincrementaldecoder("utf-16")("replace")
        if self.utf16:
            return self.utf16.decode(input, final), len(input)
        end = len(input) if final else input.rfind(b"\n") + 1
        lines = input[:end].splitlines(keepends=True)
        if lines and not self.started:
            self.started = True
            lines[0] = lines[0].removeprefix(codecs.BOM_UTF8)
        return "".join(decode_line(line, errors) for line in lines), end


# The encoding that has sys.stdin read with PipedDecoder: a text stream takes
# its decoder by name only.
PIPED = "hearth_piped"


def find_piped(name: str) -> codecs.CodecInfo | None:
    if name != PIPED:
        return None
    utf8 = codecs.lookup("utf-8")
    return codecs.CodecInfo(
        utf8.encode,
        utf8.decode,
        incrementalencoder=utf8.incrementalencoder,
        incrementaldecoder=PipedDecoder,
        name=PIPED,
    )


codecs.register(find_piped)


def set_up_stdin() -> None:
    """Have what is piped in read by PipedDecoder, for everything that asks
    with input(). Nothing is read here, and a terminal keeps its encoding.

    A byte that is not UTF-8, as in `ls | hearth`, comes in as Python gives it
    in a file's name; on most Linux systems it ended the session (#395).
    """
    if sys.stdin is None:
        # Started with none, as `hearth <&-` is: input() then raises a
        # RuntimeError, and not the EOFError that ends a session.
        sys.stdin = io.StringIO()
    if reconfigure := getattr(sys.stdin, "reconfigure", None):
        if stdin_is_terminal():
            reconfigure(errors="surrogateescape")
        else:
            reconfigure(encoding=PIPED, errors="surrogateescape")


def piped_input(stream: TextIO | None) -> str:
    """What was piped to `hearth -p`, or "" when standard input is a terminal.

    `cat error.log | hearth -p "why did this fail?"` passed no log: -p never
    read standard input (#162). The bytes are read as PipedDecoder says,
    whatever the system's own encoding.
    """
    try:
        if stream is None or stream.isatty():
            return ""
        raw = getattr(stream, "buffer", None)
        if raw is None:
            return str(stream.read()).strip()
        data = raw.read()
    except (OSError, ValueError):  # closed, or a test runner's stand-in
        return ""
    return PipedDecoder("replace").decode(data, final=True).strip()


def with_piped_input(prompt: str, piped: str) -> str:
    """The prompt for the model, after the text that was piped in with it.

    The request comes last. After the first 12,000 characters of a file,
    Qwen3.5-4B forgot the request that came before them, and was back on the
    topic when the request was repeated after them (#58).
    """
    if not piped:
        return prompt
    ticks = max((len(run) for run in re.findall(r"`+", piped)), default=0)
    fence = "`" * max(3, ticks + 1)
    return f"Input piped in with the request:\n{fence}\n{piped}\n{fence}\n\n{prompt}"


def report_bug(
    exc: Exception, settings: Settings, ui: TerminalUI, goes_on: bool = True
) -> None:
    """Show an error that nothing expected, and add where it happened to the
    debug log. For an except clause: a bug must not end the session (#89)."""
    ui.end_message()
    message = f"{type(exc).__name__}: {exc}"
    if goes_on:
        message += " (the conversation is kept)"
    if log := settings.debug_log:
        # The log itself can be what failed, such as a folder that's gone.
        try:
            with log.open("a", encoding="utf-8", errors="backslashreplace") as handle:
                handle.write(f"!!! ERROR\n{traceback.format_exc()}")
        except OSError as error:
            message += f"\nCould not write to {log}: {error}"
        else:
            message += f"\nWhere it happened is in {log}."
    else:
        message += "\nSet HEARTH_DEBUG_LOG to a file to record where it happened."
    ui.error(message)


def run_turn(
    agent: Agent,
    text: str,
    ui: TerminalUI,
    *,
    goes_on: bool = True,
    images: list[dict[str, Any]] | None = None,
) -> str | None:
    """One turn; None when it failed. goes_on: the session continues after it."""
    try:
        return agent.run(text, images) if images else agent.run(text)
    except KeyboardInterrupt:
        ui.end_message()
        ui.info("(stopped)")
    except ServerError as exc:
        ui.end_message()
        ui.error(str(exc))
    except Exception as exc:  # noqa: BLE001 - a bug must not end the session (#89)
        # Agent.run has already given every unanswered tool call a result,
        # so the conversation can go on.
        report_bug(exc, agent.settings, ui, goes_on)
    return None


def small_window_note(agent: Agent) -> str | None:
    """A warning when the model was loaded with less room than Hearth uses."""
    if (budget := agent.window_budget) >= agent.settings.context_budget:
        return None
    return (
        f"Note: {agent.settings.model} was loaded with a context window of "
        f"{agent.context_tokens:,} tokens. That leaves about {max(budget, 0):,} "
        "for the conversation, so earlier tool results will be dropped sooner "
        "than usual. `hearth --doctor` says how to fix it."
    )


def prompt_limit_note(agent: Agent) -> str | None:
    """A warning when the model's server reads little more of a request than
    Hearth's tools and instructions take (#380), or the project's instructions
    are cut for that (#448), with what else takes the room. A limit that leaves
    enough for both is kept to without a word."""
    if not (limit := agent.read_prompt_limit()):
        return None
    agent.measure_system()  # /resume may have gone to another folder
    offered = [t for t in agent.tools.values() if isinstance(t, McpTool)]
    servers = {
        name: read_schema_tokens([t for t in offered if t.server == name])
        - TOOL_LIST_TOKENS
        for name in agent.mcp_servers
    }
    remembered, _ = memory.for_prompt(agent.settings.memory_path)
    return little_room_note(
        agent.settings.model,
        limit,
        agent.limit_budget,
        agent.system_tokens,
        agent.project_cut(),
        servers,
        text_tokens(remembered),
    )


def cut_note(name: str, kept: int) -> str:
    """What the model gets of the project's instructions: Agent.project_cut."""
    if not kept:
        return f"Of {name}, the model gets nothing, as there is no room for it."
    return (
        f"Of {name}, the model gets only the first {kept:,} characters, to leave "
        "room for the conversation. Put what matters most first."
    )


# Fewer tokens than this are not worth telling the user to take out.
WORTH_NAMING = 150


def little_room_note(
    model: str,
    limit: int,
    budget: int | None,
    system: int,
    cut: tuple[str, int] | None = None,
    servers: Mapping[str, int] | None = None,
    remembered: int = 0,
) -> str | None:
    """What a prompt limit costs where Hearth's tools and instructions leave a
    conversation less than LEAST_ROOM of it, or where the project's
    instructions are cut for it, and what would make room (#448). budget is
    prompt_limit_budget's, system the system prompt's tokens, cut
    Agent.project_cut's, servers the tokens of each MCP server's tools, and
    remembered those of memory.md."""
    little = budget is None or budget - system <= LEAST_ROOM
    if not little and not cut:
        return None
    note = f"Note: {model}'s server reads only the last {limit:,} tokens of each "
    note += (
        "request, and Hearth's tools and instructions take most or all of them, "
        "so requests can lose their start, where those are (#380)."
        if little
        else "request."
    )
    if cut:
        note += " " + cut_note(*cut)
    takes = sorted((servers or {}).items(), key=lambda item: -item[1])
    sizes = [f"{name} {size:,}" for name, size in takes if size >= WORTH_NAMING]
    if sizes:
        note += (
            f" The MCP servers' tools take, in tokens: {', '.join(sizes)}. To make "
            "room, name only the tools you need under `tools` in mcp.json."
        )
    if remembered >= WORTH_NAMING:
        note += (
            f" What Hearth remembers about you takes {remembered:,} tokens: "
            "/memory lists it."
        )
    return note


def repl_prompts(style: Style, marks: bool) -> tuple[str, str]:
    """The REPL's prompt and its prompt for a message's later lines, with
    their codes marked for the line editor where it takes the marks."""
    prompts = (style.bold("›") + " ", style.dim("…") + " ")
    if not marks:
        return prompts
    return for_line_editor(prompts[0]), for_line_editor(prompts[1])


def start_voice(agent: Agent, ui: TerminalUI) -> voice.Voice | None:
    """Voice for the chat (#168), with replies read aloud; None, having said
    why, when it can't start."""
    if not stdin_is_terminal():
        ui.error("Voice needs a terminal: Enter starts and stops recording.")
        return None
    talk = voice.start(agent.settings.home, ui)
    if talk is not None:
        agent.settings.voice = True
        ui.info(
            "Voice is on: press Enter on an empty line to talk, and Enter again "
            "when you are done. Replies are read aloud. /voice turns it off."
        )
    return talk


def toggle_voice(
    arg: str, talk: voice.Voice | None, agent: Agent, ui: TerminalUI
) -> voice.Voice | None:
    """/voice: voice on if it is off, and off if it is on."""
    if arg:
        ui.error("/voice turns voice on, or off again: it takes nothing after it.")
        return talk
    if talk is None:
        return start_voice(agent, ui)
    talk.close()
    agent.settings.voice = False
    ui.info("Voice is off.")
    return None


def repl(
    agent: Agent,
    client: ChatClient,
    ui: TerminalUI,
    recorder: Recorder | None = None,
    voice_on: bool = False,
) -> int:
    marks = _setup_readline(agent.settings.history_path)
    ui.info(
        f"Hearth {__version__} · {agent.settings.model} · {client.base_url}\n"
        f"Working in {agent.ctx.cwd} · permissions: {agent.policy.mode} · /help for commands"
    )
    if note := small_window_note(agent):
        ui.info(note)
    agent.sync_mcp_tools()  # their schemas count towards the prompt limit
    if note := prompt_limit_note(agent):
        ui.info(note)
    if note := past_limit_note(agent.settings.memory_path):
        ui.info(f"Note: {note} /memory lists them.")
    show_due(agent.settings.reminders_path, ui)
    prompt, more = repl_prompts(ui.style, marks)
    # Images attached with /image, which go with the next message.
    pending: list[dict[str, Any]] = []
    talk = start_voice(agent, ui) if voice_on else None
    try:
        while True:
            ui.blank_line()
            try:
                line, as_typed = read_message(prompt, more)
            except EOFError:
                ui.info("")
                return 0
            except KeyboardInterrupt:
                ui.info("")
                continue
            finally:
                # Whatever was pressed, the last reply has been heard enough.
                if talk:
                    talk.quiet()
            line = line.strip()
            if not line:
                # With voice on, Enter on an empty line is the key to talk.
                if talk is None or not as_typed:
                    continue
                heard = talk.listen()
                if heard is None:
                    continue
                # What was said is a message, never a command.
                line, as_typed = heard, False
            # A command is one line on its own: a block or a paste that begins
            # with a slash, such as a path, is a message. So is a line that
            # begins with a file's path, as a file dropped on the prompt does.
            is_command = (
                as_typed
                and line.startswith("/")
                and not starts_with_a_file(line, agent.ctx.cwd, wsl=is_wsl())
            )
            try:
                if is_command:
                    command, _, arg = line[1:].partition(" ")
                    if command == "voice":
                        talk = toggle_voice(arg.strip(), talk, agent, ui)
                        continue
                    if command != "image":
                        if not handle_command(line, agent, client, ui, recorder):
                            return 0
                        if command in {"reset", "resume"}:
                            pending.clear()
                        continue
                    question = image_command(arg.strip(), agent, client, ui, pending)
                    if question is None:
                        continue
                    line = question
                else:
                    attach_named(line, agent, client, ui, pending)
            except Exception as exc:  # noqa: BLE001 - as in run_turn (#526)
                report_bug(exc, agent.settings, ui)
                if is_command:
                    continue
                # A message is sent without the image that could not be attached.
            images, pending = pending, []
            reply = run_turn(agent, line, ui, images=images)
            show_due(agent.settings.reminders_path, ui)
            if recorder:
                recorder.save()
            stats = agent.last_stats
            if stats.completion_tokens:
                ui.info(
                    f"[{stats.steps} step{'s' if stats.steps != 1 else ''}, "
                    f"{stats.tool_calls} tool call{'s' if stats.tool_calls != 1 else ''}, "
                    f"{stats.prompt_tokens} in / {stats.completion_tokens} out tokens]"
                )
            if talk and reply is not None:
                talk.speak(reply)
    finally:
        if talk:
            talk.close()


def main(argv: Sequence[str] | None = None) -> int:
    write_utf8()
    start_only_programs_on_the_path()
    set_up_stdin()
    args = parse_args(argv)
    ui = TerminalUI()
    try:
        settings = build_settings(args)
    except ValueError as exc:
        ui.error(str(exc))
        return 2
    if args.command == "mcp":
        return mcp_command(args, settings, ui)
    if args.action is not None:
        ui.error(f"hearth: unexpected argument {args.action!r}")
        return 2
    if args.doctor:
        return doctor(settings, ui)
    if args.command == "reminders":
        if args.watch:
            if notify.command("") is None:
                # Started anyway, it would take every reminder and show none.
                ui.error(
                    "Hearth has no way to show a desktop notification on "
                    f"{notify.system()}"
                    + (
                        " (install notify-send: libnotify-bin)"
                        if notify.system() == "linux"
                        else ""
                    )  # fmt: skip
                    + ", so it has not started watching. Reminders still show "
                    "in a session."
                )
                return 1
            return watch_reminders(settings, ui)
        try:
            ui.info(list_reminders(reminders.pending(settings.reminders_path),
                                   reminders.now()))  # fmt: skip
        except reminders.ReminderFileError as exc:
            ui.error(str(exc))
            return 1
        return 0
    if args.command == "serve":
        return serve(settings, ui, args.host, args.port, cwd=args.cwd)
    # Stop on a working folder that is not there, as serve does: started
    # anyway, every bash call failed with FileNotFoundError, which the model
    # took for a tool crash and retried (#92).
    if args.cwd is not None and not args.cwd.is_dir():
        ui.error(f"{args.cwd} is not a folder.")
        return 1
    if args.resume and (args.prompt or args.continue_):
        ui.error(
            "--resume asks which conversation to go on with. For a script, -c "
            "with -p goes on with the newest one saved in this folder."
        )
        return 2
    if args.voice and args.prompt:
        ui.error(
            "--voice is for the chat, where Enter starts and stops recording. "
            "-p answers one prompt."
        )
        return 2
    if args.voice and not stdin_is_terminal():
        ui.error("--voice needs a terminal: Enter starts and stops recording.")
        return 2
    cwd = args.cwd or Path.cwd()
    chosen: sessions.Session | None = None
    if args.resume:
        chosen = choose_session(settings, ui)
        if chosen is None:
            return 0
    elif args.continue_:
        chosen = newest_here(settings, cwd, ui)
        if chosen is None:
            ui.info(f"No conversation is saved for {cwd} yet, so this is a new one.")
    try:
        client = connect(settings)
    except ServerError as exc:
        ui.error(str(exc))
        return 1
    # Before the model loads: their tools' schemas count towards its window.
    bridge = open_mcp(settings, ui, can_ask=True)
    with client, contextlib.ExitStack() as stack:
        stack.callback(close_mcp, bridge)
        policy = PermissionPolicy(mode=settings.permission_mode, confirm=ui.confirm)
        try:
            window = load_or_warn(client, settings, ui)
        except KeyboardInterrupt:
            if args.prompt:
                ui.info("Stopped.")
                return 1
            ui.info(f"{stopped_note(settings.model)} /model NAME switches.")
            window = None
        agent = Agent(
            client=client,
            settings=settings,
            policy=policy,
            cwd=cwd,
            ui=ui,
            context_tokens=window or context_length(client, settings.model),
            mcp=bridge,
            reads_images=reads_images(client, settings.model) is not False,
        )
        # A plain -p is not saved: scripts would push real conversations
        # out of the newest 100. With -c it goes on with one, and saves.
        recorder = None
        if not args.prompt or args.continue_:
            recorder = Recorder(agent, ui, enabled=settings.save_sessions)
        if chosen and recorder and not resume(agent, chosen, recorder, ui):
            return 1
        if args.prompt:
            agent.ctx.no_terminal_chat = True
            agent.sync_mcp_tools()
            agent.read_prompt_limit()
            if cut := agent.project_cut():
                ui.info(f"({cut_note(*cut)})")
            piped = piped_input(sys.stdin)
            # As much as a tool's output. At twice that, Qwen3.5-4B-NPU
            # answered wrongly in 3 of the 9 logs whose error was in the text it
            # got. At this limit it was right in all 7 such logs, and said so
            # when the error was in the part left out (#185).
            limit = settings.tool_output_chars
            if len(piped) > limit:
                ui.info(
                    f"(The piped input is {len(piped):,} characters long. The model "
                    f"gets {limit:,} of them, from its start and its end.)"
                )
            prompt = with_piped_input(args.prompt, truncate(piped, limit))
            images: list[dict[str, Any]] = []
            attach_named(args.prompt, agent, client, ui, images, "-m NAME runs one.")
            reply = run_turn(agent, prompt, ui, goes_on=False, images=images)
            if recorder:
                recorder.save()
            return 0 if reply is not None else 1
        return repl(agent, client, ui, recorder, voice_on=args.voice)


if __name__ == "__main__":
    sys.exit(main())
