"""Terminal interface: an interactive chat, one prompt with -p, `serve`, or
`reminders`."""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import httpx

from . import __version__, memory, notify, reminders, sessions
from .agent import Agent, AgentUI, context_length, is_turn_start
from .config import (
    BACKENDS,
    CONTEXT_MARGIN,
    DEFAULT_MODEL,
    DEFAULT_PORT,
    OLLAMA_PORT,
    PERMISSION_MODES,
    Settings,
    candidate_base_urls,
    is_wsl,
    normalize_base_url,
)
from .llm import ChatClient, LemonadeClient, OllamaClient, ServerError
from .permissions import PermissionPolicy
from .serve import AGENT_MODEL, SERVE_HOST, SERVE_PORT, ProxyServer
from .tools import Tool, format_todos, list_reminders, truncate

HELP = """\
Commands:
  /help            show this help
  /models          list the models the server has downloaded
  /model NAME      switch model (Lemonade's NPU models end in -NPU)
  /mode MODE       permissions: ask, auto or readonly
  /todos           show the current checklist
  /memory          show what the assistant remembers about you
  /memory edit     open those facts in your editor
  /forget N        remove fact N, as /memory numbers them
  /reminders       list the reminders that are set
  /reminders cancel N  remove reminder N
  /reset           start a new conversation
  /sessions        list saved conversations
  /resume [N]      go back to a saved conversation
  /exit            quit (Ctrl-D works too)
Ctrl-C stops the current reply.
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
        preview = _visible(lines[0][:110].expandtabs())[:110]
        more = f" (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
        mark = self.style.dim("  ⎿ ") if ok else self.style.red("  ✗ ")
        self._write(mark + self.style.dim(preview + more) + "\n")

    def confirm(self, tool: Tool, args: dict[str, Any]) -> str:
        # The user decides from this text whether the command runs, so it must
        # show every character of it: a raw carriage return or escape sequence
        # could overwrite or hide part of the line (#90). Other tools' arguments
        # go through json.dumps, which escapes them already.
        if tool.name == "bash":
            detail = _visible(str(args.get("command")))
        else:
            detail = _describe_args(args)
        if note := tool.confirm_note(args):
            detail += f"\n  {note}"
        self._write(self.style.yellow(f"\nAllow {tool.name}?") + f"\n  {detail}\n")
        try:
            return input("  [y]es / [n]o / [a]lways for this session: ")
        except EOFError:
            return "n"

    def notice(self, text: str) -> None:
        self.info(text)

    # These three also show text that is not Hearth's own: a todo or a
    # remembered fact the model wrote, a model's name or an error as the
    # server gave it, and `hearth serve`'s log of what a client asked for.
    def info(self, text: str) -> None:
        self._write(self.style.dim(_plain(text)) + "\n")

    def warn(self, text: str) -> None:
        self._write(self.style.yellow(_plain(text)) + "\n")

    def error(self, text: str) -> None:
        self._write(self.style.red(_plain(text)) + "\n")


def _visible(text: str) -> str:
    """Text with what a terminal would not show written as escapes, such as \\r.

    Control characters (newlines and tabs too), invisible format characters
    (such as bidirectional overrides and zero-width spaces) and spaces other
    than the plain one can move the cursor, recolour, reorder or hide text, so
    the terminal would not show what is really there (#90). They are written
    as Python writes them, as in repr. When anything is escaped, a backslash is
    doubled too, so that a shown \\n can only mean a newline.
    """
    if text.isprintable():
        return text
    return "".join(c if c.isprintable() and c != "\\" else repr(c)[1:-1] for c in text)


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


def _describe_args(args: dict[str, Any]) -> str:
    shown = {
        k: (v if len(str(v)) <= 200 else str(v)[:200] + "...") for k, v in args.items()
    }
    return json.dumps(shown, indent=2).replace("\n", "\n  ")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="hearth",
        description="A personal assistant that runs locally: on an NPU through "
        "Lemonade, or on a GPU through Ollama.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["serve", "reminders"],
        help="serve: offer the model, and Hearth's agent, to editors as an "
        "OpenAI-compatible server. reminders: list the reminders that are set; "
        "with --watch, show each as a desktop notification when it is due",
    )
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
        "--port", type=int, default=SERVE_PORT, help="with serve: port to listen on"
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
    return settings


def write_utf8() -> None:
    """Have standard output and error write UTF-8, wherever they go.

    Sent to a file or a pipe on Windows, they use the ANSI code page, which
    has no ●, ⎿ or ✗: the first one stopped the program with
    UnicodeEncodeError, after the work but before anything was saved. A
    console already gets UTF-8, as does everything on Python 3.15 and later.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower()
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure and encoding.replace("-", "").replace("_", "") != "utf8":
            reconfigure(encoding="utf-8", errors="replace")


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
            num_ctx=settings.context_window,
            keep_alive=settings.keep_alive,
        )
    return LemonadeClient(
        url,
        timeout=settings.request_timeout,
        transport=transport,
        debug_log=settings.debug_log,
    )


def connect(
    settings: Settings, transport: httpx.BaseTransport | None = None
) -> ChatClient:
    """Return a client for the first server that answers.

    settings.backend becomes the server found. When no model was chosen and
    that server is not Lemonade, the model becomes the server's default; so
    does the context budget, if none was chosen and the server has one.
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
        if settings.model == DEFAULT_MODEL:
            settings.model = client.default_model
        if not settings.context_budget_set and client.default_context_budget:
            settings.context_budget = client.default_context_budget
            if isinstance(client, OllamaClient):  # made with the old window
                client.num_ctx = settings.context_window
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
    try:
        client = connect(settings, transport)
    except ServerError as exc:
        ui.error(str(exc))
        return 1
    with client:
        health = client.health()
        ui.info(f"{client.name} {health.get('version', '?')} at {client.base_url}")
        models = client.list_models()
        if isinstance(client, LemonadeClient):
            npu = [m["id"] for m in models if str(m.get("id", "")).endswith("-NPU")]
            ui.info(f"Downloaded models: {len(models)} ({len(npu)} for the NPU)")
        else:
            ui.info(f"Downloaded models: {len(models)}")
        names = {m.get("id") for m in models}
        # Ollama names a model without a tag as its :latest.
        if not {settings.model, f"{settings.model}:latest"} & names:
            ui.error(
                f"Model {settings.model} is not downloaded. Pull it with "
                f"`{client.pull_command(settings.model)}`, or pick one with --model."
            )
            return 1
        ui.info(f"Model {settings.model}: ready")
        return check_window(client, settings, ui)


def check_window(client: ChatClient, settings: Settings, ui: TerminalUI) -> int:
    """Load the model as Hearth does and fail if its window is too small."""
    needed = settings.context_window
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
        f"({settings.max_tokens:,}) + {CONTEXT_MARGIN:,} for the tool list.\n"
    )
    fits = window - settings.max_tokens - CONTEXT_MARGIN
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


def load_model(client: ChatClient, settings: Settings, ui: TerminalUI) -> None:
    """Have the server load the model with room for Hearth's budget.

    Left to choose, Lemonade fits the window to the memory free at load time:
    31,535 tokens one day and 9,007 the next on the same machine. A model
    already loaded with enough room is left alone, as loading it again takes a
    while.
    """
    needed = settings.context_window
    if client.loaded_window(settings.model) < needed:
        ui.info(f"Loading {settings.model} with a context window of {needed:,} tokens…")
        client.load(settings.model, needed)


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


def load_or_warn(client: ChatClient, settings: Settings, ui: TerminalUI) -> int:
    """load_model, then return the window; if the load fails, carry on without."""
    try:
        load_model(client, settings, ui)
    except ServerError as exc:
        ui.error(
            f"Could not load {settings.model} with a context window of "
            f"{settings.context_window:,} tokens: {exc}\n{client.name} will choose the "
            "window when the model loads. `hearth --doctor` checks it."
        )
    else:
        if warning := on_cpu_warning(client, settings):
            ui.warn(warning)
    return context_length(client, settings.model)


def serve(
    settings: Settings,
    ui: TerminalUI,
    host: str = SERVE_HOST,
    port: int = SERVE_PORT,
    transport: httpx.BaseTransport | None = None,
    cwd: Path | None = None,
) -> int:
    """Run the OpenAI-compatible server until Ctrl-C."""
    if cwd is not None and not cwd.is_dir():
        ui.error(f"{cwd} is not a folder.")
        return 1
    try:
        client = connect(settings, transport)
    except ServerError as exc:
        ui.error(str(exc))
        return 1
    with client:
        try:
            server = ProxyServer(
                (host, port),
                client,
                settings,
                log=ui.info,
                cwd=cwd,
                context_tokens=context_length(client, settings.model),
            )
        except OSError as exc:
            ui.error(f"Cannot listen on {host}:{port}: {exc.strerror or exc}")
            return 1
        with server:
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
        self.session = sessions.Session(cwd=self.agent.ctx.cwd)

    def save(self) -> None:
        agent, session = self.agent, self.session
        if not self.enabled or not agent.messages:
            return
        session.messages = agent.messages
        session.todos = agent.ctx.todos
        session.working = agent.ctx.cwd
        session.model = agent.settings.model
        session.backend = agent.settings.backend or ""
        folder = agent.settings.sessions_path
        try:
            sessions.save(session, folder)
        except OSError as exc:
            if not self._warned:  # once: the next turn would fail the same way
                self._warned = True
                self.ui.warn(
                    f"Could not save the conversation in {folder}: "
                    f"{exc.strerror or exc}"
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
    if not arg.isdecimal() or not 1 <= int(arg) <= len(shown):
        ui.error(
            f"Give the number of a conversation, 1 to {len(shown)}, as /sessions "
            "lists them: /resume 1"
        )
        return None
    return shown[int(arg) - 1]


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
    if not sessions.same_folder(folder, agent.ctx.cwd):
        ui.notice(
            f"That conversation was in {_visible(str(folder))}, so Hearth works "
            "there now."
        )
    agent.reset()
    agent.messages.extend(session.messages)
    agent.ctx.todos = list(session.todos)
    agent.ctx.cwd = agent.cwd = folder
    recorder.session = session
    title = _visible(session.title) or "(no title)"
    ui.info(f"Resumed “{title}”: {_turns(session)}, saved {_when(session)}.")
    if session.model and session.model != agent.settings.model:
        ui.info(f"It was with {session.model}; it goes on with {agent.settings.model}.")
    if session.todos:
        ui.info(format_todos(agent.ctx.todos))
    return True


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
            resume(agent, chosen, recorder, ui)
    elif command == "models":
        try:
            models = client.list_models()
        except ServerError as exc:
            ui.error(str(exc))
            return True
        for model in models:
            mark = "*" if model.get("id") == agent.settings.model else " "
            labels = ", ".join(model.get("labels", []))
            ui.info(f" {mark} {model.get('id')}  [{model.get('recipe', '')}] {labels}")
    elif command == "model":
        if not arg:
            ui.info(f"Current model: {agent.settings.model}")
        else:
            agent.settings.model = arg
            agent.context_tokens = load_or_warn(client, agent.settings, ui)
            ui.info(f"Switched to {arg}.")
            if note := small_window_note(agent):
                ui.info(note)
    elif command == "mode":
        try:
            agent.policy.set_mode(arg)
            agent.settings.permission_mode = arg
            ui.info(f"Permission mode: {arg}")
        except ValueError as exc:
            ui.error(str(exc))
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


def reminders_command(arg: str, path: Path, ui: TerminalUI) -> None:
    """/reminders lists them; /reminders cancel N removes reminder N."""
    word, _, number = arg.partition(" ")
    try:
        if not arg:
            found = reminders.pending(path)
            ui.info(list_reminders(found, reminders.now()))
            if found:
                ui.info("/reminders cancel N removes reminder N.")
        elif word == "cancel" and number.strip().lstrip("#").isdigit():
            gone = reminders.cancel(path, int(number.strip().lstrip("#")))
            if gone is None:
                ui.error(
                    f"There is no reminder {number.strip()}. /reminders lists them."
                )
            else:
                ui.info(f"Cancelled reminder {gone.id}: {gone.text}")
        else:
            ui.error("Type /reminders to list them, or /reminders cancel N.")
    except reminders.ReminderFileError as exc:
        ui.error(str(exc))


def show_due(path: Path, ui: TerminalUI) -> None:
    """Show the reminders that have come due, and take them out of the file:
    at startup, those that came due while Hearth was closed (or the watcher
    was not running), and after each turn, those that came due during it."""
    at = reminders.now()
    try:
        due = reminders.take_due(path, at)
    except reminders.ReminderFileError as exc:
        ui.error(f"Reminders: {exc}")
        return
    for reminder in due:
        ui.warn(f"Reminder: {reminders.announcement(reminder, at)}")


def watcher_status(settings: Settings) -> str:
    """One line for --doctor: whether `hearth reminders --watch` is running."""
    at = reminders.now()
    if reminders.watcher_running(settings.home, at):
        return "Reminder watcher: running"
    try:
        waiting = len(reminders.pending(settings.reminders_path))
    except reminders.ReminderFileError:
        waiting = 0
    line = "Reminder watcher: not running, so reminders show only in a session"
    if waiting:
        line += f" ({waiting} set)"
    return line + ". `hearth reminders --watch` starts it; the wiki says how at login."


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
            ui.error(f"Reminder {reminder.id} ({reminder.text}) is lost: {exc}")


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
                waiting = [r for r in reminders.pending(path) if not r.unshown]
                if upcoming := waiting:
                    ahead = (upcoming[0].due - reminders.now()).total_seconds()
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
    if not arg.isdecimal() or not 1 <= int(arg) <= len(facts):
        ui.error(
            f"Give the number of a fact, 1 to {len(facts)}, as /memory lists "
            "them: /forget 1"
        )
        return
    try:
        [gone] = memory.remove(path, [int(arg) - 1])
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
        subprocess.run([*command, str(path)], check=False)
    except OSError as exc:
        ui.error(f"Could not open {path} with {command[0]}: {exc.strerror or exc}")
        return
    except KeyboardInterrupt:
        ui.info("")
    count = len(memory.read_facts(path))
    ui.info(f"{path.name} holds {count} fact{'' if count == 1 else 's'}.")
    if note := past_limit_note(path):
        ui.warn(f"{note} Make room with /forget N or /memory edit.")


def _setup_readline(history: Path) -> None:
    try:
        import readline
    except ImportError:  # pragma: no cover - Windows without pyreadline
        return
    history.parent.mkdir(parents=True, exist_ok=True)
    try:
        readline.read_history_file(history)
    except OSError:
        pass
    readline.set_history_length(1000)
    import atexit

    atexit.register(readline.write_history_file, history)


def lines_waiting(windows: bool = os.name == "nt") -> bool:
    """Whether more input is there already: lines pasted together, not typed.

    A paste of five lines arrived as five lines, each sent as a turn of its
    own, and a permission prompt in the first turn took the second line for
    its answer (#162). Nobody types a line within PASTE_WAIT of the one
    before, so a line that is there by then came in the same paste.

    Tried on Linux with GNU readline, with libedit and with no line editor.
    Not on Windows, where select does not take the console and no other
    check has been tried: there a paste is still read a line at a time.
    Input that is piped in is left as it is, a line to a turn.
    """
    if windows:
        return False
    try:
        if not sys.stdin.isatty():
            return False
        return bool(select.select([sys.stdin], [], [], PASTE_WAIT)[0])
    except (OSError, ValueError, AttributeError):  # closed, or not a real file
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
        pass
    return "\n".join(lines), len(lines) == 1 and not block


def piped_input(stream: TextIO | None) -> str:
    """What was piped to `hearth -p`, or "" when standard input is a terminal.

    `cat error.log | hearth -p "why did this fail?"` passed no log: -p never
    read standard input (#162). The bytes are read as UTF-8 whatever the
    system's own encoding, or as UTF-16 when they start with its byte order
    mark, as a file written by Windows PowerShell does.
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
    wide = data[:2] in (b"\xff\xfe", b"\xfe\xff")
    return data.decode("utf-16" if wide else "utf-8-sig", errors="replace").strip()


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


def run_turn(
    agent: Agent, text: str, ui: TerminalUI, *, goes_on: bool = True
) -> str | None:
    """One turn; None when it failed. goes_on: the session continues after it."""
    try:
        return agent.run(text)
    except KeyboardInterrupt:
        ui.end_message()
        ui.info("(stopped)")
    except ServerError as exc:
        ui.end_message()
        ui.error(str(exc))
    except Exception as exc:  # noqa: BLE001 - a bug must not end the session (#89)
        # Agent.run has already given every unanswered tool call a result,
        # so the conversation can go on.
        ui.end_message()
        message = f"{type(exc).__name__}: {exc}"
        if goes_on:
            message += " (the conversation is kept)"
        if log := agent.settings.debug_log:
            # The log itself can be what failed, such as a folder that's gone.
            try:
                with log.open("a", encoding="utf-8") as handle:
                    handle.write(f"!!! ERROR\n{traceback.format_exc()}")
            except OSError as error:
                message += f"\nCould not write to {log}: {error}"
            else:
                message += f"\nWhere it happened is in {log}."
        else:
            message += "\nSet HEARTH_DEBUG_LOG to a file to record where it happened."
        ui.error(message)
    return None


def small_window_note(agent: Agent) -> str | None:
    """A warning when the model was loaded with less room than Hearth uses."""
    if agent.budget >= agent.settings.context_budget:
        return None
    return (
        f"Note: {agent.settings.model} was loaded with a context window of "
        f"{agent.context_tokens:,} tokens. That leaves about {max(agent.budget, 0):,} "
        "for the conversation, so earlier tool results will be dropped sooner "
        "than usual. `hearth --doctor` says how to fix it."
    )


def repl(
    agent: Agent,
    client: ChatClient,
    ui: TerminalUI,
    recorder: Recorder | None = None,
) -> int:
    _setup_readline(agent.settings.history_path)
    ui.info(
        f"Hearth {__version__} · {agent.settings.model} · {client.base_url}\n"
        f"Working in {agent.ctx.cwd} · permissions: {agent.policy.mode} · /help for commands"
    )
    if note := small_window_note(agent):
        ui.info(note)
    if note := past_limit_note(agent.settings.memory_path):
        ui.info(f"Note: {note} /memory lists them.")
    show_due(agent.settings.reminders_path, ui)
    prompt = ui.style.bold("\n› ")
    more = ui.style.dim("… ")
    while True:
        try:
            line, as_typed = read_message(prompt, more)
        except EOFError:
            ui.info("")
            return 0
        except KeyboardInterrupt:
            ui.info("")
            continue
        line = line.strip()
        if not line:
            continue
        # A command is one line on its own: a block or a paste that begins
        # with a slash, such as a path, is a message.
        if as_typed and line.startswith("/"):
            if not handle_command(line, agent, client, ui, recorder):
                return 0
            continue
        run_turn(agent, line, ui)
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


def main(argv: Sequence[str] | None = None) -> int:
    write_utf8()
    args = parse_args(argv)
    ui = TerminalUI()
    try:
        settings = build_settings(args)
    except ValueError as exc:
        ui.error(str(exc))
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
    with client:
        policy = PermissionPolicy(mode=settings.permission_mode, confirm=ui.confirm)
        agent = Agent(
            client=client,
            settings=settings,
            policy=policy,
            cwd=cwd,
            ui=ui,
            context_tokens=load_or_warn(client, settings, ui),
        )
        # A plain -p is not saved: scripts would push real conversations
        # out of the newest 100. With -c it goes on with one, and saves.
        recorder = None
        if not args.prompt or args.continue_:
            recorder = Recorder(agent, ui, enabled=settings.save_sessions)
        if chosen and recorder and not resume(agent, chosen, recorder, ui):
            return 1
        if args.prompt:
            piped = piped_input(sys.stdin)
            limit = settings.tool_output_chars * 2
            if len(piped) > limit:
                ui.info(
                    f"(The piped input is {len(piped):,} characters long. The model "
                    f"gets {limit:,} of them, from its start and its end.)"
                )
            prompt = with_piped_input(args.prompt, truncate(piped, limit))
            reply = run_turn(agent, prompt, ui, goes_on=False)
            if recorder:
                recorder.save()
            return 0 if reply is not None else 1
        return repl(agent, client, ui, recorder)


if __name__ == "__main__":
    sys.exit(main())
