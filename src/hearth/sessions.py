"""Saved conversations, in ~/.hearth/sessions, for `hearth --continue` (#161).

Each conversation is one JSON file, `<started>-<id>.json`, written again after
every turn. Its messages are kept in OpenAI form, as the agent holds them, so a
conversation can go on under another model or server. The files hold whatever
the model read (file contents, command output, web pages), which can include
keys, so only their owner can read them: 0600 in a folder that is 0700, as on
Linux and macOS a private key is.

Two Hearths can have the same conversation open. The second to save it leaves
the other's file alone and goes on in a file of its own (#393).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from . import reminders
from .config import encode_text
from .images import KEY as ATTACHED
from .images import as_saved
from .tools import as_named

# Saved conversations kept; older ones are deleted when a newer one is saved.
KEEP = 100
# Characters of the first request that make a conversation's title.
TITLE_CHARS = 60
# Seconds a save waits for another Hearth's, which takes a few milliseconds.
LOCK_WAIT = 1.0
VERSION = 1


class BrokenSession(ValueError):
    """A session file that cannot be read: half-written, edited, or not ours."""

    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(
            f"Could not read the saved conversation {path}: {reason}. "
            "Delete the file if it is not needed."
        )
        self.path = path


@dataclass
class Session:
    """One saved conversation.

    cwd: the folder it started in, which `hearth --continue` looks for.
    working: where the tools were working when it was saved, which a `cd` in
    bash may have moved.
    """

    cwd: Path
    working: Path | None = None
    model: str = ""
    backend: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    todos: list[dict[str, str]] = field(default_factory=list)
    # The short names in the messages for MCP servers' long ids, each with the
    # server and the id (ShortIds.saved).
    short_ids: dict[str, list[str]] = field(default_factory=dict)
    started: datetime = field(default_factory=lambda: datetime.now().astimezone())
    updated: datetime | None = None
    id: str = field(default_factory=lambda: secrets.token_hex(3))
    title: str = ""
    # The file it was read from or is written to; set by save and load.
    path: Path | None = None
    # A digest of that file as this Hearth last read or wrote it. The time it
    # was changed would not do: file systems round it.
    digest: str = ""
    # The tool that first brought text someone else wrote into it, such as
    # an email, which makes every MCP call that acts ask (Agent.outside_from,
    # #339). outside_saved is False for a file saved before that, which kept
    # no such record: see `outside`.
    outside_from: str | None = None
    outside_saved: bool = True

    @property
    def file_name(self) -> str:
        return f"{self.started:%Y%m%d-%H%M%S}-{self.id}.json"

    def turns(self, is_turn_start: Callable[[dict[str, Any]], bool]) -> int:
        return sum(1 for m in self.messages if is_turn_start(m))

    def outside(
        self, found_in: Callable[[list[dict[str, Any]]], str | None]
    ) -> str | None:
        """outside_from, or for a file saved before #339 what found_in finds
        in the messages (agent.outside_source)."""
        return self.outside_from if self.outside_saved else found_in(self.messages)

    def to_json(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "id": self.id,
            "title": self.title,
            "started": self.started.isoformat(),
            "updated": (self.updated or self.started).isoformat(),
            "cwd": str(self.cwd),
            "working": str(self.working or self.cwd),
            "model": self.model,
            "backend": self.backend,
            "todos": self.todos,
            "short_ids": self.short_ids,
            "outside_from": self.outside_from,
            "messages": [as_saved(message) for message in self.messages],
        }


def title_of(text: str) -> str:
    """A title from the first request: its first line, cut short."""
    line = next((s.strip() for s in text.splitlines() if s.strip()), "")
    if len(line) > TITLE_CHARS:
        line = line[: TITLE_CHARS - 1].rstrip() + "…"
    return line


def save(session: Session, folder: Path, keep: int = KEEP) -> Path:
    """Write the session to its file in folder, then delete all but the newest keep.

    The file is written whole to a temporary file beside it and renamed over
    the old one, so a crash part way through leaves the last good copy.

    When another process has changed the file, it is left alone and the session
    goes to a new one, with an id of its own: both conversations are kept, and
    session.path is another one than before (#393).
    """
    _private_folder(folder)
    session.updated = datetime.now().astimezone()
    if not session.title:
        first = next((m for m in session.messages if m.get("role") == "user"), None)
        if first and isinstance(first.get("content"), str):
            session.title = title_of(first["content"])
    with contextlib.ExitStack() as stack:
        # Two Hearths that save at once take turns, or both could find the file
        # unchanged. Without the lock, as for a while after a Hearth died with
        # it, the conversation is saved all the same.
        with contextlib.suppress(OSError):
            stack.enter_context(
                reminders.locked(folder, error=TimeoutError, wait=LOCK_WAIT)
            )
        path = session.path or folder / session.file_name
        if session.path and _changed(session.path, session.digest):
            session.id = secrets.token_hex(3)
            path = folder / session.file_name
        data = _as_bytes(session.to_json())
        handle, temporary = tempfile.mkstemp(dir=folder, prefix=".", suffix=".tmp")
        try:
            # mkstemp makes the file 0600 already.
            with os.fdopen(handle, "wb") as out:
                out.write(data)
            reminders.once_free(lambda: os.replace(temporary, path))
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
        session.path, session.digest = path, _digest(data)
        # Also with the lock, or one that another Hearth saves just now could
        # be deleted as an old one.
        prune(folder, keep, spare=path)
    return path


def _as_bytes(saved: dict[str, Any]) -> bytes:
    """The text of a session file. A file's name can hold what UTF-8 has no
    bytes for, which is saved as \ufffd (#395). In the two folders it is
    written as a JSON escape, such as \\udce9, so that loading the file gives
    the same folder (#422)."""
    text = json.dumps(saved, ensure_ascii=False, indent=1)
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        folders = {key: saved[key] for key in ("cwd", "working")}
        text = json.dumps(
            json.loads(encode_text(text)) | folders, ensure_ascii=False, indent=1
        )
        return text.encode("utf-8", errors="backslashreplace")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _changed(path: Path, digest: str) -> bool:
    """Whether another process has written the file since it had this digest."""
    try:
        return _digest(reminders.once_free(path.read_bytes)) != digest
    except FileNotFoundError:
        return False  # deleted, so there is nothing in it to keep
    except OSError:
        # Still not readable after a second. Taken for changed, no turn is
        # lost: not this conversation's, nor one that may be in the file.
        return True


def _private_folder(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":  # mkdir's mode leaves a folder that was there as it was
        folder.chmod(0o700)


def files(folder: Path) -> list[Path]:
    """The session files in folder, the last saved first."""
    try:
        found = [p for p in folder.glob("*.json") if p.is_file()]
    except OSError:
        return []

    def saved(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    return sorted(found, key=lambda p: (saved(p), p.name), reverse=True)


def prune(folder: Path, keep: int = KEEP, spare: Path | None = None) -> None:
    """Delete all but the newest keep session files, never spare. One that is
    open in another program on Windows is left for a later save."""
    for path in [p for p in files(folder) if p != spare][max(keep - 1, 0) :]:
        with contextlib.suppress(PermissionError):
            path.unlink(missing_ok=True)


def load(path: Path, wait: bool = True) -> Session:
    """Read a session file, or raise BrokenSession naming it.

    wait: when it may not be read just then, as while another Hearth replaces
    it on Windows, try for a second before calling it broken (#393).
    """
    try:
        raw = reminders.once_free(path.read_bytes) if wait else path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except OSError as exc:
        raise BrokenSession(path, exc.strerror or str(exc)) from exc
    except UnicodeDecodeError as exc:
        raise BrokenSession(path, "it is not UTF-8") from exc
    except json.JSONDecodeError as exc:
        raise BrokenSession(path, f"it is not whole JSON ({exc.msg})") from exc
    try:
        if not isinstance(data, dict):
            raise TypeError("not an object")
        messages = data["messages"]
        todos = data.get("todos") or []
        short_ids = data.get("short_ids") or {}
        if not isinstance(messages, list) or not all(map(_is_message, messages)):
            raise TypeError("messages is not a list of messages")
        if not isinstance(todos, list) or not all(
            isinstance(t, dict) and isinstance(t.get("content"), str) for t in todos
        ):
            raise TypeError("todos is not a list of items")
        if not isinstance(short_ids, dict) or not all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(text, str) for text in pair)
            for pair in short_ids.values()
        ):
            raise TypeError("short_ids is not a table of names")
        outside = data.get("outside_from")
        if outside is not None and not isinstance(outside, str):
            raise TypeError("outside_from is not a tool's name")
        started = datetime.fromisoformat(data["started"])
        updated = datetime.fromisoformat(data.get("updated") or data["started"])
        return Session(
            # Before #422 a folder's name was saved with a \ufffd for what UTF-8
            # has no bytes for.
            cwd=Path(as_named(data["cwd"])),
            working=Path(as_named(data.get("working") or data["cwd"])),
            model=str(data.get("model", "")),
            backend=str(data.get("backend", "")),
            messages=messages,
            todos=[
                {"content": t["content"], "status": str(t.get("status", "pending"))}
                for t in todos
            ],
            short_ids=short_ids,
            started=started,
            updated=updated,
            id=str(data.get("id", "")),
            title=str(data.get("title", "")),
            path=path,
            digest=_digest(raw),
            outside_from=outside,
            outside_saved="outside_from" in data,
        )
    except (KeyError, TypeError, ValueError) as exc:
        what = f"{exc.args[0]} is missing" if isinstance(exc, KeyError) else str(exc)
        raise BrokenSession(path, f"it is not a Hearth conversation ({what})") from exc


def _is_message(message: Any) -> bool:
    """Whether turns can run with the message in the conversation (#516). It is
    refused only for what every turn fails on, as the user cannot go on with a
    conversation that does not load."""
    if not isinstance(message, dict) or not isinstance(message.get("role"), str):
        return False
    # Every turn takes a result's len(), so it must have one. Hearth writes text.
    content = message.get("content")
    if message["role"] == "tool" and not isinstance(content, str | list | dict):
        return False
    calls, images = message.get("tool_calls") or [], message.get(ATTACHED) or []
    return (
        isinstance(calls, list)
        and isinstance(images, list)
        and all(isinstance(each, dict) for each in [*calls, *images])
        and all(isinstance(call.get("function") or {}, dict) for call in calls)
    )


def recent(folder: Path) -> tuple[list[Session], list[BrokenSession]]:
    """The saved sessions, the last saved first, and the files that are broken."""
    found: list[Session] = []
    broken: list[BrokenSession] = []
    wait = True
    for path in files(folder):
        try:
            found.append(load(path, wait))
        except BrokenSession as exc:
            broken.append(exc)
            # Files that can never be read, as those of another user, must not
            # take a second each: there can be a hundred.
            wait = wait and not isinstance(exc.__cause__, PermissionError)
    return found, broken


def same_folder(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a == b
