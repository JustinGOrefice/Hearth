"""Short names for the long ids in MCP servers' results (#251).

Outlook.com gives an event an id of 140 characters, in which a stretch of 32
stands twice in a row. bonsai-2:27b wrote the stretch three times, and wrote the
same again after it had read the id once more, so it could not move an event it
had just made. So the model never sees such an id: it sees hearth-id-4f9a2c, and
a call that gives that name reaches the server with the id.

A wrong copy is never put right to the nearest id there is. The ids of one
mailbox differ in a few characters, so that could change another event.
"""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Callable, Iterator, Mapping
from typing import Any

# Ids up to this long stay as they are. Models copy the ones that are common:
# Gmail's have 16 characters, Google Calendar's 26, a git hash 40, and the
# longest usual hash, SHA-256, has 64. The one that was seen to go wrong had
# 140. No model has been tried on the lengths between, and a name takes
# something away too: it does not work inside a filter, the one place where
# Outlook's list-mail-messages takes a conversation's id, which should have 76
# characters (conversationId eq '...'). So one of a length between stays whole.
LONGEST_KEPT = 100
# An argument's or a field's name that says its value is an id, or a token to
# get the next page with, which has to go back unchanged too. A field such as
# contentBytes or data can hold base64 that looks the same, and is no id.
_ID_FIELD = re.compile(r"(?:ids?|token|cursor)$", re.IGNORECASE)
_ID = re.compile(r"[A-Za-z0-9_-]+={0,2}")
# Letters and digits in a row, as no id made of words has them:
# notes-on-the-meeting-of-2026-03-13-about-...
_NO_WORDS = re.compile(r"(?=[A-Za-z]{0,15}[0-9])[A-Za-z0-9]{16}")
# A string in JSON text that may be a long id: the whole of it, so not after a
# quote that is part of a longer string (\"), and not the name of a field.
_LONG_STRING = re.compile(rf'(?<!\\)"([A-Za-z0-9_=-]{{{LONGEST_KEPT + 1},}})"(?!\s*:)')
# Where a result may have JSON: a line that starts as an object or a list does.
_JSON_START = re.compile(r"^[ \t]*(?=[\[{])", re.MULTILINE)
# Such lines that turn out to be no JSON, before the rest is left as it is.
_JSON_TRIES = 20

PREFIX = "hearth-id-"
# A whole value that can only be meant as a short name, right or not.
_LIKE_NAME = re.compile(rf"\s*{PREFIX}\S*\s*", re.IGNORECASE)
_NAME = re.compile(rf"{PREFIX}[0-9a-f]{{6}}")
# A name that ends there: one with a letter more is another, copied wrong.
_WHOLE_NAME = re.compile(rf"{_NAME.pattern}(?![A-Za-z0-9])")
# A string in JSON text, with the colon after it if it is the name of a field.
_JSON_STRING = re.compile(r'("(?:[^"\\]|\\.)*")(\s*:)?')


def is_long_id(text: str) -> bool:
    """Whether a value is an id too long for a small model to copy."""
    return (
        len(text) > LONGEST_KEPT
        and _ID.fullmatch(text) is not None
        and _NO_WORDS.search(text) is not None
    )


class ShortIds:
    """The short names of one conversation, each for one id of one server.

    A name is made at random. So text in an email, or in a server's result,
    cannot hold one that works, and a name the model copies wrong is no other
    item's.
    """

    def __init__(self) -> None:
        # By name: the server the id came from, and the id. And back.
        self._ids: dict[str, tuple[str, str]] = {}
        self._names: dict[tuple[str, str], str] = {}

    def shorten(self, server: str, text: str) -> str:
        """A server's result with a short name for each long id that is a
        value of its own in JSON. An id that came before keeps its name.

        To be done before the result is cut to its limit: an id that was cut
        would be another id.
        """
        if not _LONG_STRING.search(text):
            return text
        parts, done = [], 0
        for start, end, ids in _json_values(text):
            for whole in ids:
                self._name(server, whole)
            parts.append(text[done:start])
            parts.append(
                _LONG_STRING.sub(
                    lambda found: json.dumps(
                        self._names.get((server, found[1]), found[1])
                    ),
                    text[start:end],
                )
            )
            done = end
        return "".join([*parts, text[done:]])

    def _name(self, server: str, whole: str) -> None:
        if (server, whole) in self._names:
            return
        while (name := PREFIX + secrets.token_hex(3)) in self._ids:
            pass
        self._add(name, server, whole)

    def _add(self, name: str, server: str, whole: str) -> None:
        self._ids[name] = (server, whole)
        self._names[(server, whole)] = name

    def restore(self, server: str, args: dict[str, Any]) -> dict[str, Any]:
        """The arguments with the id in place of each short name that is a
        whole value and stands for an id of this server."""
        if not _may_have_name(args):
            return args

        def stands_for(name: str) -> str:
            owner, whole = self._ids.get(name.strip(), ("", ""))
            return whole if owner == server else name

        restored: dict[str, Any] = _each_name(args, stands_for)
        return restored

    def refusal(self, server: str, args: dict[str, Any]) -> str:
        """Why a call may not go to the server with these arguments, which
        `restore` has been through, or "" if it may.

        A short name means nothing to a server, so none is sent: not one that
        stands for no id of that server, nor one of this conversation's inside
        longer text, where it is not turned back. An email or a file would keep
        it, and a filter would find nothing.
        """
        if not _may_have_name(args):
            return ""
        left: list[str] = []

        def note(name: str) -> str:
            left.append(name)
            return name

        _each_name(args, note)
        name = left[0].strip() if left else ""
        # Not hearth-id-4f9a2c/attachments: that name is right, and reading the
        # item again would only give it once more.
        if name and (name in self._ids or not self._known(_WHOLE_NAME, name)):
            if owner := self._ids.get(name, ("", ""))[0]:
                return (
                    f"{name} stands for an id from the MCP server {owner}, and only "
                    f"{owner}'s tools take it. {server} was not called."
                )
            return (
                f"there is no id for {name}, so {server} was not called. Such a "
                "name stands for a long id in an earlier result of this "
                f"conversation. Call a tool of {server} that lists or reads the "
                "item again, and give the id as its result shows it."
            )
        if name := self._known(_NAME, json.dumps(args)):
            return (
                f"{name} stands for a long id only as the whole value of an "
                f"argument, and here it is inside longer text, so {server} was not "
                "called. Leave it out of the text, or give it alone in an argument "
                "that takes the id."
            )
        return ""

    def _known(self, pattern: re.Pattern[str], text: str) -> str:
        """The first name of this conversation in a text, or ""."""
        return next((n for n in pattern.findall(text) if n in self._ids), "")

    def clear(self) -> None:
        self._ids.clear()
        self._names.clear()

    def saved(self) -> dict[str, list[str]]:
        """The names as a saved conversation keeps them: {name: [server, id]}."""
        return {name: [server, whole] for name, (server, whole) in self._ids.items()}

    def load(self, saved: Mapping[str, list[str]]) -> None:
        """Take the names of a saved conversation, in place of any there are."""
        self.clear()
        for name, (server, whole) in saved.items():
            self._add(name, server, whole)


def _json_values(text: str) -> Iterator[tuple[int, int, list[str]]]:
    """Each JSON object or list in a result that starts on a line of its own:
    where it is, and the long ids in it.

    A result can have several: a server written in Python sends a list as one
    piece of text for each item, and some put a line of words before the JSON.
    """
    ids: list[str] = []

    def note(fields: list[tuple[str, Any]]) -> None:
        for name, value in fields:
            if _ID_FIELD.search(name):
                values = value if isinstance(value, list) else [value]
                ids.extend(v for v in values if isinstance(v, str) and is_long_id(v))

    # Called for each object, at any depth.
    decoder = json.JSONDecoder(object_pairs_hook=note)
    at = tries = 0
    while tries < _JSON_TRIES and (line := _JSON_START.search(text, at)):
        ids.clear()
        try:
            _, end = decoder.raw_decode(text, line.end())
        except (ValueError, RecursionError):
            at, tries = line.end() + 1, tries + 1
            continue
        yield line.end(), end, list(ids)
        at = end


def _may_have_name(args: dict[str, Any]) -> bool:
    """Whether any text in the arguments may be or hold a short name. Few calls
    have one, and the rest need no walk through all that is in them, which a
    call nested deeper than Python goes would end the turn with."""
    return PREFIX in json.dumps(args).lower()


def _each_name(value: Any, change: Callable[[str], str]) -> Any:
    """A value with `change` made to each short name that is a whole value in
    it, at any depth, and in text that holds JSON too: a model can send an
    argument that takes an object as text."""
    if isinstance(value, dict):
        return {key: _each_name(item, change) for key, item in value.items()}
    if isinstance(value, list):
        return [_each_name(item, change) for item in value]
    if not isinstance(value, str) or PREFIX not in value.lower():
        return value
    if _LIKE_NAME.fullmatch(value):
        return change(value)
    if not value.lstrip().startswith(("{", "[")):
        return value
    try:
        json.loads(value)
    except (ValueError, RecursionError):
        return value

    def inside(found: re.Match[str]) -> str:
        if found[2]:
            return found[0]
        text = json.loads(found[1])
        changed = _each_name(text, change)
        return found[0] if changed == text else json.dumps(changed)

    # The rest of the text is kept as it was written: it can be a file's.
    return _JSON_STRING.sub(inside, value)
