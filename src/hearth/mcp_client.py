"""A synchronous bridge to MCP servers (#159). Needs the `mcp` extra.

The SDK's client is async only, and Hearth is synchronous with threads. One
background thread runs an event loop that opens every server, each held open
by a task of its own: the SDK's async library (anyio) needs a connection to be
closed by the task that opened it. Hearth's side calls through
`run_coroutine_threadsafe` with a time limit, and Ctrl-C cancels the waiting
call. `hearth serve`'s request threads share the one bridge.

Only `list_tools`, `call_tool`, `bring_back`, `close` and the status for /mcp
and --doctor are public, so the rest of Hearth never sees async code.

A server may ask the user something in the middle of a call (form
elicitation: Google's mail server asks before it sends). The question comes
in on the loop's thread, and is answered on the thread that made the call,
where the terminal is: `_run` hands it to `ask` between its short waits.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import difflib
import functools
import json
import logging
import os
import queue
import re
import threading
import time
import traceback
import warnings
from collections.abc import AsyncIterator, Callable, Coroutine, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO, TypeVar
from urllib.parse import quote

import httpx2
import mcp_types
from mcp import (
    Client,
    ClientSession,
    InputRequiredRoundsExceededError,
    StdioServerParameters,
)
from mcp.client.auth import OAuthFlowError, OAuthRegistrationError
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import (
    ConnectionClosedError,
    MCPDeprecationWarning,
    MCPError,
    SessionNotFoundError,
)
from pydantic import ValidationError

from . import __version__
from .config import encode_text
from .mcp_auth import (
    LoginListener,
    LoginNeeded,
    LoginRefused,
    TokenStore,
    oauth_provider,
)
from .mcp_config import McpConfig, ServerConfig
from .mcp_tools import (
    CallError,
    Form,
    FormAnswer,
    FormError,
    McpTool,
    StartedError,
    parse_form,
    prepare_schema,
    result_text,
    tool_name,
    unique_names,
)
from .tools import Tool, ToolError

T = TypeVar("T")
# Seconds between checks for Ctrl-C while a call waits.
_WAIT_SLICE = 0.1
# Tools a server may list, in pages, before the rest are left out.
_MAX_PAGES = 20
# Seconds a message waits for each try to bring a server back (#391). The last is
# for every one after it too. One that is back mostly answers well within half a
# second, and one on a computer that is off can take its whole `start_timeout`.
_WAITS = (2.0, 2.0, 0.5)
# Seconds from each try to the next. The last is for every one after it too.
_PAUSES = (5.0, 10.0, 20.0, 40.0, 60.0)
# Times a program on this computer is started again without answering a call.
_PROGRAM_TRIES = 3


# How the SDK settles on a protocol version: "auto", but for the tests of
# servers that speak an older one.
_CONNECT_MODE = "auto"


class _Deadline(Exception):
    """A call ran out of its time limit (not a TimeoutError from inside it)."""


class _SessionLost(CallError):
    """A call was not run, as the server no longer has Hearth's session."""


@dataclass
class _Call:
    """One call in flight, and the questions its server has for the user."""

    tool: str
    questions: queue.SimpleQueue[tuple[Form, asyncio.Future[FormAnswer]]] = field(
        default_factory=queue.SimpleQueue
    )
    # The HTTP status of each answer to the call itself. What else is asked in the
    # meantime is not among them.
    answers: list[int] = field(default_factory=list)
    # And of the last answer to anything that was asked for it.
    last: int = 0
    # Whether it was sent, and has not been refused with an HTTP 3xx or 4xx.
    may_have_run: bool = False
    # Whether the SDK has it. On an older protocol the SDK still sends a call that
    # Hearth has given up on, once it has connected or signed in.
    handed_over: bool = False
    # Whether the server said that it was still working on it, and has given no
    # result since. So the tool was started, however the call ends (#570).
    started: bool = False

    @property
    def not_run(self) -> bool:
        """Whether the server cannot have run it: all it got is a 404, after at
        most a redirect or a 401, which the SDK itself sends it again for."""
        return self.answers[-1:] == [404] and set(self.answers) <= {307, 308, 401, 404}


# The call a task on the loop belongs to. The SDK answers a question from
# tasks it starts inside the call, which inherit this.
_CALL: contextvars.ContextVar[_Call | None] = contextvars.ContextVar(
    "hearth_mcp_call", default=None
)
# The name of the server that a task on the loop belongs to, for the log.
_SERVER: contextvars.ContextVar[str] = contextvars.ContextVar(
    "hearth_mcp_server", default=""
)


@dataclass(eq=False)  # each is a connection of its own
class ServerState:
    config: ServerConfig
    status: str = "starting"  # running, failed, stopped
    error: str = ""
    tools: list[mcp_types.Tool] = field(default_factory=list)
    client: Client | None = None
    stop: asyncio.Event | None = None
    task: asyncio.Task[None] | None = None
    tokens: TokenStore | None = None
    # The program and the folder it was started with, if a ${VAR} was put in:
    # each as its entry has it, for an error that names it.
    written: dict[str, str] = field(default_factory=dict)
    calls: list[_Call] = field(default_factory=list)
    # Whether a notice already said it stopped, so it is said once.
    told: bool = False
    # The HTTP status of its last answer: the SDK's error for a 503 is the same
    # as for a 401.
    http_status: int = 0
    # Whether the server has run since Hearth started, on this connection or one
    # before it.
    ran: bool = False
    # Whether another try may help once it has failed (#391), how many there
    # have been since it last answered a call, and when the next may begin.
    again: bool = True
    tries: int = 0
    next_try: float = 0.0
    # The try under way, or ended and not looked at yet: the new connection,
    # the task that opens it, when it began, and how many calls wait for it.
    fresh: ServerState | None = None
    trial: asyncio.Task[None] | None = None
    tried_at: float = 0.0
    waiting: int = 0

    @property
    def lost(self) -> bool:
        """Whether it failed, and Hearth tries it again by itself."""
        given_up = self.config.command and self.tries >= _PROGRAM_TRIES
        return self.status == "failed" and self.again and not given_up

    @property
    def what_next(self) -> str:
        """For /mcp: what happens now to a server that failed, or ""."""
        if self.status != "failed":
            return ""
        if not self.again:
            return "restart Hearth once that is corrected"
        if not self.lost:
            return "restart Hearth to start it"
        if self.trial is not None:
            return "Hearth is trying it again"
        return "Hearth tries it again as you send messages"

    @property
    def needs_login(self) -> bool:
        """Whether only a new sign-in, or the right secret, can help."""
        if self.tokens is None:
            return False
        if failed := self.tokens.failed_renewal:
            return failed.refused
        return self.tokens.read_tokens() is None

    @property
    def not_renewed(self) -> str:
        """Why its saved sign-in was not renewed, or "" if nothing failed. It
        may run all the same: some servers want a sign-in only for a call."""
        return self.tokens.not_renewed if self.tokens is not None else ""

    @property
    def error_for_model(self) -> str:
        """`error`, as a result the model reads gives it. What to check for a
        sign-in that was not renewed is the user's: a model with a shell might
        look at the secret itself."""
        if not self.error or self.error != self.not_renewed:
            return self.error
        if self.needs_login:
            return f"{self.error}. Only the user can act on this: tell them"
        return f"{self.error}. Hearth tries it again at the user's next message"


@dataclass(frozen=True)
class _Listed:
    """The bridge, as a tool has it that was listed from one connection. Once
    another has taken its place, a tool of that name can be another one (#391)."""

    bridge: McpBridge
    state: ServerState
    schema: dict[str, Any] | None

    def call_tool(self, server: str, tool: str, args: dict[str, Any]) -> str:
        return self.bridge.call_tool(server, tool, args, self)

    def check(self, tool: str, now: ServerState) -> None:
        """Refuse a call to a tool that changed: what was approved, and what the
        model knows, is the tool as it was."""
        if now is not self.state and _schema_of(tool, now) != self.schema:
            raise CallError(
                f"Hearth has connected to the MCP server {now.config.name} again, and "
                f"its tool {tool} is gone or takes other arguments now. It was not run"
            )


class McpBridge:
    def __init__(
        self,
        config: McpConfig,
        home: Path,
        *,
        debug_log: Path | None = None,
        login: LoginListener | None = None,
        say: Callable[[str], None] = print,
        ask: Callable[[Form], FormAnswer] | None = None,
    ) -> None:
        self.config = config
        self.home = home
        self.login = login
        self.say = say
        # Puts a server's question to the user, on the thread that made the
        # call. None where nobody can answer (`hearth serve`): servers are
        # then not told that Hearth can ask.
        self.ask = ask
        self.servers = {s.name: ServerState(s) for s in config.enabled}
        # Bumped when a server's tools change, so the agent fetches them again.
        self.version = 0
        self._notices: list[str] = []
        # Notices about an entry's own names, said once however often the
        # tools are listed.
        self._said: set[str] = set()
        # The same about names that two servers' tools have, when they were last
        # listed.
        self._clashes: set[str] = set()
        # Connections that are of no more use, until they have closed.
        self._old: set[ServerState] = set()
        self._lock = threading.Lock()
        # A stdio server's stderr: the debug log, never the terminal.
        self._errlog: TextIO = _open_log(debug_log)
        _quiet_libraries(self._errlog, config.enabled)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="hearth-mcp", daemon=True
        )
        self._thread.start()
        self._closed = False

    # -- public -------------------------------------------------------------------

    def start(self) -> None:
        """Start every server, in parallel, each within its `start_timeout`."""
        if self.servers:
            self._run(self._start_all(), None)

    def bring_back(self) -> None:
        """Try the servers that failed once more, and take back those that
        answer (#391).

        Called as a message is sent, before its first request: with no timer, an
        idle Hearth does nothing, and the tools do not change within a turn. The
        message waits as long as `_WAITS` says, and only for a try that has just
        begun. One that takes longer goes on, for a later message to find.
        """
        if any(state.lost for state in self.servers.values()) and not self._closed:
            with contextlib.suppress(_Deadline):
                self._run(self._bring_back(), max(_WAITS) + 1)

    def list_tools(self, taken: Iterable[str] = ()) -> dict[str, Tool]:
        """Every running server's tools, by the name the model calls them."""
        offered: list[tuple[ServerState, mcp_types.Tool]] = []
        for state in self.servers.values():
            if state.status != "running":
                continue
            wanted = state.config.tools
            for tool in state.tools:
                if wanted is None or tool.name in wanted:
                    offered.append((state, tool))
            notices = unknown_names(state.config, [t.name for t in state.tools])
            notices += unknown_arguments(
                state.config, {t.name: t.input_schema for t in state.tools}
            )
            for notice in notices:
                if notice not in self._said:
                    self._said.add(notice)
                    self._warn(notice)
        names, notices = unique_names(
            [(s.config.name, t.name) for s, t in offered], taken
        )
        for notice in notices:
            if notice not in self._clashes:
                self._warn(notice)
        self._clashes = set(notices)
        tools: dict[str, Tool] = {}
        for state, tool in offered:
            name = names.get((state.config.name, tool.name))
            if name is None:
                continue
            hints = (
                tool.annotations.model_dump(exclude_none=True, by_alias=True)
                if tool.annotations
                else {}
            )
            tools[name] = McpTool(
                _Listed(self, state, tool.input_schema),
                state.config.name,
                tool.name,
                tool.description or tool.title or tool.name,
                tool.input_schema,
                name=name,
                read_only=tool.name in state.config.read_only,
                always_ask=tool.name in state.config.always_ask,
                unless=state.config.ask_unless.get(tool.name),
                from_others=tool.name in state.config.from_others,
                draft=tool.name in state.config.drafts,
                annotations=hints,
            )
        return tools

    def call_tool(
        self,
        server: str,
        tool: str,
        args: dict[str, Any],
        listed: _Listed | None = None,
    ) -> str:
        """listed: where the tool is from, or None for the connection there is."""
        state = self.servers.get(server)
        if state is None or state.status != "running":
            why = f": {state.error_for_model}" if state and state.error else ""
            raise CallError(f"the MCP server {server} is not running{why}")
        # A character that UTF-8 has no bytes for, as one in a file's name, would
        # end the connection to the server (#395).
        args = json.loads(encode_text(json.dumps(args, ensure_ascii=False)))
        timeout = state.config.timeout
        call = _Call(tool)
        try:
            return self._run(self._call(state, call, args, listed), timeout, call)
        except _Deadline:
            raise CallError(
                f"{server} did not answer within {timeout:g} seconds",
                call.handed_over,
            ) from None
        except CallError as exc:
            exc.may_have_run |= call.started
            raise
        except Exception as exc:
            if not call.started:
                raise
            kind = "" if isinstance(exc, ToolError) else f"{type(exc).__name__}: "
            raise StartedError(f"{kind}{exc}") from None

    def not_running(self, server: str) -> str | None:
        """Why the server is not running ("" if not known), or None if it is,
        for the model: "is not signed in: run `hearth mcp login calendar`"."""
        state = self.servers.get(server)
        if state is not None and state.status == "running":
            return None
        return state.error_for_model if state is not None else ""

    def not_renewed(self) -> list[str]:
        """One line for each server that runs, but whose saved sign-in was not
        renewed: it lists its tools, and will refuse a call."""
        return [
            f"MCP server {name}: {why}."
            for name, state in self.servers.items()
            if state.status == "running" and (why := state.not_renewed)
        ]

    def instructions(self) -> dict[str, str]:
        """By server, the `instructions` of its entry in mcp.json (#302)."""
        return {s.name: s.instructions for s in self.config.servers if s.instructions}

    def from_others(self) -> set[str]:
        """The tools listed in `from_others`, their servers running or not."""
        return {
            tool_name(server.name, tool)
            for server in self.config.servers
            for tool in server.from_others
        }

    def take_notices(self) -> list[str]:
        """What happened to servers since the last call: one line each."""
        with self._lock:
            for state in self.servers.values():
                self._tell(state)
            notices, self._notices = self._notices, []
        return notices

    def _tell(self, state: ServerState) -> None:
        """Add the notice that a server failed, once. The caller has the lock."""
        if state.status != "failed" or state.told:
            return
        state.told = True
        notice = (
            f"MCP server {state.config.name} is not running: {state.error}. "
            f"Its tools are left out{' until it is back' if state.lost else ''}."
        )
        if state.again and not state.lost:
            notice += (
                f" Hearth started it again {state.tries} times, and stops there. "
                "Restart Hearth to start it."
            )
        self._notices.append(notice)

    def close(self) -> None:
        """Stop every server, with its process tree, and the loop."""
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._run(self._stop_all(), 15.0)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5.0)
        with contextlib.suppress(Exception):
            self._loop.close()
        self._errlog.close()

    def __enter__(self) -> McpBridge:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- the loop's side ----------------------------------------------------------

    def _run(
        self,
        coro: Coroutine[Any, Any, T],
        timeout: float | None,
        call: _Call | None = None,
    ) -> T:
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            # In short waits: a long one is not woken by Ctrl-C everywhere
            # (on Windows, never).
            # Only the deadline is _Deadline: a TimeoutError the call itself
            # raises (a time limit inside the SDK) comes out of result() as is.
            while True:
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    future.cancel()
                    raise _Deadline
                wait = _WAIT_SLICE if left is None else min(left, _WAIT_SLICE)
                done, _ = concurrent.futures.wait([future], timeout=wait)
                if done:
                    return future.result()
                if call is not None:
                    # The time the user takes to answer is not the server's.
                    waited = self._answer(call)
                    if deadline is not None:
                        deadline += waited
        except BaseException:
            # Ctrl-C while waiting: the call is cancelled on the server too.
            future.cancel()
            raise

    def _answer(self, call: _Call) -> float:
        """Put the call's waiting questions to the user: the seconds it took."""
        began = time.monotonic()
        while self.ask is not None:
            try:
                form, reply = call.questions.get_nowait()
            except queue.Empty:
                break
            # Ctrl-C here ends the call, as it does while the server works.
            answer = self.ask(form)
            self._loop.call_soon_threadsafe(_settle, reply, answer)
        return time.monotonic() - began

    async def _start_all(self) -> None:
        await asyncio.gather(*(self._start(s) for s in self.servers.values()))
        for state in self.servers.values():
            if state.status == "failed":  # just now, so the chat opens without it
                state.next_try = time.monotonic() + _PAUSES[0]

    async def _bring_back(self) -> None:
        self._take_ended()
        for state in self.servers.values():
            due = state.trial is None and time.monotonic() >= state.next_try
            if state.lost and due and not self._closed:
                self._try_again(state)
        for state in list(self.servers.values()):
            wait = _WAITS[min(state.tries, len(_WAITS) - 1)]
            left = state.tried_at + wait - time.monotonic()
            if state.status == "failed" and state.trial is not None and left > 0:
                await asyncio.wait([state.trial], timeout=left)
        self._take_ended()

    def _take_ended(self) -> None:
        for state in list(self.servers.values()):
            # The try of a running server is for the call that lost its session.
            if state.status == "failed" and state.trial and state.trial.done():
                self._take(state)

    def _try_again(self, state: ServerState) -> asyncio.Task[None]:
        """Open a new connection to a server, beside what is left of the old."""
        if state.trial is None:
            state.fresh = ServerState(
                state.config, tries=state.tries + 1, ran=state.ran
            )
            state.trial = asyncio.create_task(self._start(state.fresh))
            state.tried_at = time.monotonic()
        return state.trial

    def _take(self, state: ServerState) -> None:
        """Put the connection of a try that has ended in the place of the old
        one, or keep why there is none."""
        fresh, state.fresh, state.trial = state.fresh, None, None
        assert fresh is not None
        name = state.config.name
        pause = _PAUSES[min(fresh.tries, len(_PAUSES)) - 1]
        fresh.next_try = state.tried_at + pause
        with self._lock:
            if fresh.status == "running":
                if state.status == "failed":
                    self._tell(state)  # nobody may have read that it had failed
                    self._notices.append(
                        f"MCP server {name} is running now, with its tools."
                    )
                self.servers[name] = fresh
                self.version += 1
            else:
                if state.status != "failed":
                    state.status = "failed"
                    self.version += 1
                state.error = fresh.error or "it stopped"
                state.tokens = fresh.tokens  # with why a sign-in was not renewed
                state.again, state.tries = fresh.again, fresh.tries
                state.next_try = fresh.next_try
                if not state.lost:
                    state.told = False  # from here on it is for the user to mend
        self._old.add(state)
        self._close_old(state)

    def _close_old(self, state: ServerState) -> None:
        """Close a connection that is of no more use, but not while the call of
        another chat still waits on it for an answer."""
        if state not in self._old or state.calls:
            return
        if state.stop is not None:
            state.stop.set()
        if state.task is None or state.task.done():
            self._old.discard(state)
        else:
            state.task.add_done_callback(lambda _: self._old.discard(state))

    async def _start(self, state: ServerState) -> None:
        ready = asyncio.Event()
        state.stop = asyncio.Event()
        state.task = asyncio.create_task(self._hold(state, ready))
        limit = state.config.start_timeout
        try:
            await asyncio.wait_for(ready.wait(), limit)
        except TimeoutError:
            if not state.task.cancelling():  # `_stop_all` may have
                state.task.cancel()
            with contextlib.suppress(BaseException):
                await state.task
            state.status = "failed"
            state.error = f"it did not start within {limit:g} seconds"
        except asyncio.CancelledError:
            state.task.cancel()  # Ctrl-C: a login must not finish after it
            raise

    async def _hold(self, state: ServerState, ready: asyncio.Event) -> None:
        """Open the server, list its tools, and keep it open until stopped."""
        _SERVER.set(state.config.name)  # a task of its own: it ends with it
        try:
            async with self._open(state) as client:
                # A later SDK may lack the method, or not let it be replaced.
                with contextlib.suppress(AttributeError):
                    _note_rounds(client.session)
                state.tools = await self._fetch_tools(client)
                if state.tokens is not None:
                    # A login has worked now, and not before: the server took
                    # the new tokens.
                    state.tokens.replace_saved()
                state.client = client
                state.status = "running"
                state.ran = True
                ready.set()
                assert state.stop is not None
                async with contextlib.AsyncExitStack() as stack:
                    watcher = await self._watch_tools(state, client, stack)
                    try:
                        await state.stop.wait()
                    finally:
                        if watcher is not None:
                            watcher.cancel()
                            with contextlib.suppress(BaseException):
                                await watcher
        except asyncio.CancelledError:
            if state.status == "starting":
                raise
        except BaseException as exc:  # noqa: BLE001 - said in a notice instead
            if state.status != "stopped" and state not in self._old:
                state.again = _may_come_back(exc, state)
                state.status = "failed"
                state.error = describe(exc, state)
        finally:
            state.client = None
            # Not one that was replaced: a thread that has just looked it up would
            # take the server to have stopped.
            if state.status == "running" and state not in self._old:
                state.status = "stopped"
            ready.set()
            # A try that failed changes no tools: nobody has been given any.
            if self.servers.get(state.config.name) is state:
                with self._lock:
                    self.version += 1

    @contextlib.asynccontextmanager
    async def _open(self, state: ServerState) -> AsyncIterator[Client]:
        config = state.config
        common: dict[str, Any] = {
            "message_handler": self._handler(state),
            "client_info": mcp_types.Implementation(name="hearth", version=__version__),
            "mode": _CONNECT_MODE,
            # A result that does not fit the tool's outputSchema is still one the
            # model can read. The SDK would raise an error that quotes it (#494).
            "validate_tool_results": False,
        }
        if self.ask is not None:
            common["elicitation_callback"] = self._questions(state)
        if config.command:
            # Not the project's folder: `npx NAME`, `python -m NAME` and, on
            # Windows, what npx.cmd starts all look in the folder they run in.
            folder = Path(config.cwd or self.home).absolute()
            if not config.cwd:
                folder.mkdir(parents=True, exist_ok=True)
            command = config.command
            if os.path.dirname(command):  # else a name, for the PATH
                command = str(folder / command)
            if in_folder := config.has_variable("cwd"):
                state.written[str(folder)] = config.entry["cwd"]
            if in_folder or config.has_variable("command"):
                state.written[command] = config.entry["command"]
            params = StdioServerParameters(
                command=command,
                args=config.args,
                env=config.env or None,
                cwd=str(folder),
            )
            from mcp.client.stdio import stdio_client

            async with Client(stdio_client(params, self._errlog), **common) as client:
                yield client
            return
        assert config.url is not None
        auth = None
        if config.auth == "oauth":
            auth, state.tokens = oauth_provider(
                config, self.home, login=self.login, say=self.say, warn=self._warn
            )
        async with httpx2.AsyncClient(
            headers=config.headers,
            auth=auth,
            timeout=httpx2.Timeout(config.timeout, connect=10.0),
            follow_redirects=True,
            event_hooks={
                "request": [_note_sending],
                "response": [functools.partial(_note_answer, state)],
            },
        ) as http:
            transport = streamable_http_client(config.url, http_client=http)
            async with Client(transport, **common) as client:
                yield client

    async def _watch_tools(
        self, state: ServerState, client: Client, stack: contextlib.AsyncExitStack
    ) -> asyncio.Task[None] | None:
        """Fetch the tools again when the server says they changed.

        From protocol version 2026-07-28 that comes through a
        `subscriptions/listen` stream; before it, as a notification, which
        `_handler` takes. A server that offers neither keeps its first list.
        """
        try:
            subscription = await stack.enter_async_context(
                client.listen(tools_list_changed=True)
            )
        except Exception:  # noqa: BLE001 - an older protocol, or not offered
            return None

        async def follow() -> None:
            with contextlib.suppress(Exception):
                async for _ in subscription:
                    await self._refresh(state)

        return asyncio.create_task(follow())

    def _handler(self, state: ServerState) -> Any:
        async def handle(message: Any) -> None:
            if isinstance(message, mcp_types.ToolListChangedNotification):
                asyncio.get_running_loop().create_task(self._refresh(state))

        return handle

    def _questions(self, state: ServerState) -> Any:
        """What the SDK calls when the server asks the user something."""
        name = state.config.name

        async def elicit(
            context: Any, params: mcp_types.ElicitRequestParams
        ) -> mcp_types.ElicitResult:
            # An older server asks from outside the call's task: the question
            # is then for the one call it has in flight, if it is only one.
            call = _CALL.get() or (state.calls[0] if len(state.calls) == 1 else None)
            if call is None:
                return mcp_types.ElicitResult(action="cancel")
            if not isinstance(params, mcp_types.ElicitRequestFormParams):
                self._warn(
                    f"MCP server {name} asked to open a web page before it "
                    f"would run {call.tool}, which Hearth does not do. "
                    "The call was declined."
                )
                return mcp_types.ElicitResult(action="decline")
            try:
                form = parse_form(
                    name, call.tool, params.message, params.requested_schema
                )
            except FormError as exc:
                self._warn(
                    f"MCP server {name} asked a question Hearth cannot show "
                    f"before it would run {call.tool}: {exc}. The call was declined."
                )
                return mcp_types.ElicitResult(action="decline")
            reply: asyncio.Future[FormAnswer] = (
                asyncio.get_running_loop().create_future()
            )
            call.questions.put((form, reply))
            answer = await reply
            if answer is None:
                return mcp_types.ElicitResult(action="decline")
            return mcp_types.ElicitResult(action="accept", content=answer)

        return elicit

    async def _refresh(self, state: ServerState) -> None:
        if state.client is None:
            return
        try:
            state.tools = await self._fetch_tools(state.client, refresh=True)
        except Exception:  # noqa: BLE001 - keep the tools it had
            return
        with self._lock:
            self.version += 1

    @staticmethod
    async def _fetch_tools(client: Client, refresh: bool = False) -> list[Any]:
        tools: list[Any] = []
        cursor: str | None = None
        for _ in range(_MAX_PAGES):
            page = await client.list_tools(
                cursor=cursor, cache_mode="refresh" if refresh else "use"
            )
            tools.extend(page.tools)
            cursor = page.next_cursor
            if not cursor:
                break
        return tools

    async def _call(
        self,
        state: ServerState,
        call: _Call,
        args: dict[str, Any],
        listed: _Listed | None = None,
    ) -> str:
        """Make the call, and once more on a new session if the server had lost
        the one it was made on, as it has after a restart (#391)."""
        # As another call may have since this one looked the server up.
        state = self.servers[state.config.name]
        listed = listed or _Listed(self, state, _schema_of(call.tool, state))
        listed.check(call.tool, state)
        try:
            return await self._call_once(state, call, args)
        except _SessionLost:
            call.handed_over = False
            state = await self._new_session(state, call.tool)
            listed.check(call.tool, state)
            return await self._call_once(state, call, args)

    async def _new_session(self, state: ServerState, tool: str) -> ServerState:
        """Connect again to a server that lost its session, to call the tool.
        Calls that find it lost at the same time share the new one."""
        name = state.config.name
        if self.servers[name] is state and not self._closed:
            if state.trial and state.trial.done() and not state.waiting:
                # Ctrl-C ended the call it was for, and the server may have come
                # back or stopped since.
                assert state.fresh is not None
                self._old.add(state.fresh)
                self._close_old(state.fresh)
                state.fresh = state.trial = None
            trial = self._try_again(state)
            state.waiting += 1
            try:
                await asyncio.wait([trial])  # Ctrl-C ends the wait, and not the try
            finally:
                state.waiting -= 1
            if state.trial is trial:
                self._take(state)
        now = self.servers[name]
        if now is state or now.status != "running":
            raise CallError(
                f"the MCP server {name} lost its session, and Hearth could not "
                f"connect to it again: {now.error_for_model}. {tool} was not run"
            )
        return now

    @staticmethod
    async def _session_gone(client: Client) -> bool:
        """Whether a 404 to a call means that the server lost the session. One
        that is the tool's own does not: the server answers another request."""
        try:
            await asyncio.wait_for(client.list_tools(cache_mode="refresh"), 5.0)
        except SessionNotFoundError:
            return True
        except Exception:  # noqa: BLE001 - not certain, so no second call
            return False
        return False

    async def _call_once(
        self, state: ServerState, call: _Call, args: dict[str, Any]
    ) -> str:
        client = state.client
        tool = call.tool
        if client is None:
            raise CallError(f"the MCP server {state.config.name} is not running")
        _SERVER.set(state.config.name)
        token = _CALL.set(call)
        state.calls.append(call)
        # A program gets it at once. For a server on the web, see _note_sending.
        call.may_have_run = bool(state.config.command)
        call.handed_over = True
        try:
            result = await client.call_tool(tool, args)
            state.tries, state.next_try = 0, 0.0  # it works
        except MCPError as exc:
            # By its type, which the SDK gives only to an HTTP 404: a tool's own
            # error can have the same words.
            lost = isinstance(exc, SessionNotFoundError)
            if lost and await self._session_gone(client):
                name = state.config.name
                if call.not_run:
                    raise _SessionLost(
                        f"the MCP server {name} lost its session, so {tool} was not run"
                    ) from None
                raise CallError(
                    f"the MCP server {name} lost its session after it was asked to "
                    f"run {tool}",
                    may_have_run=True,
                ) from None
            if self.ask is None and _wants_an_answer(exc):
                # McpTool.run adds a sentence to the text of a started call.
                when, end = ("while", "") if call.started else ("before", ".")
                raise CallError(
                    f"{state.config.name} asks the user a question {when} it "
                    f"runs {tool}, and nobody can answer it here. It can be "
                    f"answered in Hearth's own chat in the terminal{end}"
                ) from None
            if await self._died(client, call, exc):
                # The server died: say so once, and drop its tools. Not before
                # why is known: the agent of another request to `hearth serve`
                # may take the notice first.
                name = state.config.name
                why = ""
                try:
                    why = await self._why_it_ended(state)
                finally:  # also when Ctrl-C ends the wait
                    state.status = "failed"
                    state.error = why or "it stopped"
                    state.again = state.again and not state.needs_login
                    with self._lock:
                        self.version += 1
                said = f"the MCP server {name} stopped during the call"
                if state.error == str(LoginNeeded(name)):
                    said = f"the MCP server {name} {state.error}"
                elif state.error != "it stopped":
                    said += f": {state.error_for_model}"
                raise CallError(said, call.may_have_run) from None
            if isinstance(exc, ConnectionClosedError) or str(exc) == _ERROR_PAGE:
                # In the SDK's words: the answer did not come, as when a proxy
                # waits for less time than Hearth does.
                raise CallError(str(exc), call.may_have_run) from None
            if call.may_have_run and (why := _not_usable(exc, state.config)):
                raise CallError(
                    f"{state.config.name} gave no result: {why}", may_have_run=True
                ) from None
            if exc.code not in _SDK_CODES:
                raise ToolError(str(exc)) from None
            if said := _in_own_words(str(exc), state.config):
                raise CallError(
                    f"{state.config.name} gave no result: {said}", call.may_have_run
                ) from None
            raise ToolError(_without_values(str(exc), state.config)) from None
        except ValidationError as exc:  # its text quotes the answer
            raise CallError(
                f"{state.config.name} gave no result: the answer was not a tool's "
                f"result ({_kinds(exc)})",
                call.may_have_run,
            ) from None
        except InputRequiredRoundsExceededError:
            raise CallError(
                f"{state.config.name} gave no result: it had still not finished when "
                "Hearth stopped asking",
                call.may_have_run,
            ) from None
        finally:
            state.calls.remove(call)
            _CALL.reset(token)
            self._close_old(state)
        return result_text(
            result.content, result.structured_content, bool(result.is_error)
        )

    @staticmethod
    async def _why_it_ended(state: ServerState) -> str:
        """Why the connection to a server that died ended, or "" if nothing
        says.

        A server that lists its tools to anyone refuses the call, and the
        sign-in the call then needs ends the connection. The call itself hears
        only that it is gone: `_hold` gets the error, once it has closed.
        """
        if state.stop is not None:
            state.stop.set()
        if state.task is not None:
            await asyncio.wait([state.task], timeout=5.0)
        if state.not_renewed:
            return state.not_renewed
        if state.tokens is not None and state.tokens.read_tokens() is None:
            return str(LoginNeeded(state.config.name))
        return state.error

    @staticmethod
    async def _died(client: Client, call: _Call, exc: MCPError) -> bool:
        """Whether an error means the connection is gone, not that a tool failed.

        The SDK reports a dropped connection as CONNECTION_CLOSED (-32000), but
        a running server may answer with that code and any message too ("the
        issue is closed"). So a second request decides: a server that answers
        it in any way is alive.

        But not one that answers both with HTTP 400. That is how many servers
        refuse a session they no longer have, where the specification wants a
        404. It can mean other things, so the call is not made again (#391).
        """
        refused = call.answers[-1:] == [400]
        if exc.code != mcp_types.CONNECTION_CLOSED and not refused:
            return False
        try:
            # Not ping, which 2026-07-28 removed: a request every server has.
            await asyncio.wait_for(client.list_tools(cache_mode="refresh"), 5.0)
        except MCPError as again:
            # An answer of any kind, an error too, is a live server.
            if refused and call.last == 400:
                return True
            return again.code == mcp_types.CONNECTION_CLOSED
        except Exception:  # noqa: BLE001 - no answer: the connection is gone
            return True
        return False

    async def _stop_all(self) -> None:
        tasks, tries, trials = [], [], []
        for state in self.servers.values():
            if (fresh := state.fresh) is None or state.trial is None:
                continue
            tries.append(fresh)
            trials.append(state.trial)
            # A try that has not connected yet does not wait for `stop`. Cancelled
            # once: a second time would end the clean-up that stops a program.
            if fresh.task is None:
                state.trial.cancel()
            elif fresh.status == "starting" and not fresh.task.cancelling():
                fresh.task.cancel()
        for state in [*self.servers.values(), *tries, *self._old]:
            if state.status == "running":
                state.status = "stopped"
            if state.stop is not None:
                state.stop.set()
            if state.task is not None:
                tasks.append(state.task)
        if tasks:
            await asyncio.wait(tasks, timeout=10.0)
        for trial in trials:
            trial.cancel()
        if trials:
            await asyncio.wait(trials, timeout=1.0)

    def _warn(self, text: str) -> None:
        with self._lock:
            if text not in self._notices:
                self._notices.append(text)


def _settle(reply: asyncio.Future[FormAnswer], answer: FormAnswer) -> None:
    if not reply.done():
        reply.set_result(answer)


async def _is_call(request: httpx2.Request) -> bool | None:
    """Whether a request is the call of a tool itself, or None if it cannot be read."""
    try:
        # Read, as the request that follows a redirect is made from a stream.
        message = json.loads(await request.aread())
    except ValueError:  # a GET, or a renewal of the sign-in, which is a form
        return False
    except Exception:  # noqa: BLE001 - an error here would end the connection
        return None
    return isinstance(message, dict) and message.get("method") == "tools/call"


async def _note_sending(request: httpx2.Request) -> None:
    """Have a tool's call note when it goes out: not before Hearth is signed in and
    connected."""
    call = _CALL.get()
    if call is None or await _is_call(request) is False:
        return

    async def note(event: str, info: dict[str, Any]) -> None:
        sent = event.endswith("send_request_body.started")
        if sent and info["request"].method == b"POST":  # not a CONNECT to a proxy
            call.may_have_run = True

    request.extensions["trace"] = note


async def _note_answer(state: ServerState, response: httpx2.Response) -> None:
    """Keep the HTTP status of a server's answer, for a tool's call with it."""
    request = response.request
    if request.method != "POST":
        return
    state.http_status = response.status_code
    if (call := _CALL.get()) is not None:
        call.last = response.status_code
        is_call = await _is_call(request)
        if is_call is None:
            call.answers.append(0)  # so it is not certain that it was not run
        elif is_call:
            call.answers.append(response.status_code)
            call.may_have_run = not 300 <= response.status_code < 500


def _note_rounds(session: ClientSession) -> None:
    """Have a tool's call note when its server answers that it is still working. The
    SDK asks again by itself then, and makes each request with this method, for a
    program on this computer too. Not as the SDK's middleware, which can change in
    any 2.x release: no server would start then."""
    send = session.call_tool

    async def call_tool(*args: Any, **kwargs: Any) -> Any:
        result = await send(*args, **kwargs)
        if (call := _CALL.get()) is not None:
            unfinished = isinstance(result, mcp_types.InputRequiredResult)
            # A question alone is not that: the server asks before it goes on.
            call.started = unfinished and (call.started or not result.input_requests)
        return result

    session.call_tool = call_tool  # type: ignore[method-assign]


def _schema_of(tool: str, state: ServerState) -> dict[str, Any] | None:
    return next((t.input_schema for t in state.tools if t.name == tool), None)


def _may_come_back(exc: BaseException, state: ServerState) -> bool:
    """Whether a server that failed may run on another try (#391) with nothing
    changed by the user: it has run, or the error says that it is down or busy.
    Not with a mistake in its entry, a program that is not there or a sign-in
    to make."""
    exc = _first(exc) or exc
    if isinstance(exc, LoginNeeded | LoginRefused):
        failed = state.tokens.failed_renewal if state.tokens else None
        return failed is not None and not failed.refused  # that service is down
    if state.status != "starting":
        return True
    if isinstance(exc, MCPError) and exc.code == mcp_types.CONNECTION_CLOSED:
        return True  # it was started, or had begun to answer, and ended
    if state.config.command:
        return False
    if isinstance(exc, MCPError):
        # A 404 is a wrong url, or a server that has not loaded all of itself. Not
        # a 401 or a 403: repeating a refused token can get this computer banned.
        # One that has run can have a page of a proxy in its place for a while.
        status = state.http_status
        return status in (404, 408, 429) or status >= 500 or state.ran and status < 400
    return isinstance(
        exc,
        httpx2.NetworkError | httpx2.TimeoutException | httpx2.RemoteProtocolError,
    )


def _wants_an_answer(exc: MCPError) -> bool:
    """Whether a call failed because its server wanted to ask the user
    something, and Hearth had not said it could: the server's own refusal, or
    the SDK's when the question came anyway."""
    return exc.code == mcp_types.MISSING_REQUIRED_CLIENT_CAPABILITY or (
        exc.code == mcp_types.INVALID_REQUEST and "licitation" in str(exc)
    )


def _open_log(path: Path | None) -> TextIO:
    """The debug log to append to, or the null device without one (or when
    it cannot be opened: a server's stderr is not worth stopping for)."""
    # Escapes what UTF-8 has no bytes for: `logging` prints a line that it cannot
    # write to the terminal, as it was.
    how: dict[str, Any] = {"encoding": "utf-8", "errors": "backslashreplace"}
    if path is not None:
        try:
            return open(path, "a", **how)  # noqa: SIM115 - closed in close()
        except OSError:
            pass
    return open(os.devnull, "w", **how)  # noqa: SIM115


_LOG_HANDLERS: dict[str, logging.Handler] = {}


class _NoSecrets(logging.Formatter):
    """What the SDK logs, without what it quotes.

    Of an error, its type and where it was raised, never its text: pydantic's
    quotes the answer that did not fit, cut short in the middle, and with it
    parts of a token. Its name for what did not fit is kept. In the rest, a ${VAR} in mcp.json has its name where its
    value would be, and where a url has one, no address is kept: a server may
    give the value back in a form of its own."""

    def __init__(self, servers: list[ServerConfig]) -> None:
        super().__init__()
        self.servers = servers
        self.no_addresses = any(server.has_variable("url") for server in servers)

    @functools.cached_property
    def hide_values(self) -> Callable[[str], str]:
        return _hide_values(self.servers)

    def format(self, record: logging.LogRecord) -> str:
        text = record.getMessage()
        if cut := _CONTENT_TYPE.match(text) or _CUT_SHORT.match(text):
            text = cut[0]
        text = self.hide_values(text)
        if self.no_addresses:
            text = _hide_addresses(text)
        error = _first(record.exc_info[1]) if record.exc_info else None
        if error is not None:
            kind = type(error).__name__
            if isinstance(error, ValidationError):
                kind += f": {_kinds(error)}"
            where = "".join(traceback.format_tb(error.__traceback__))
            text = f"{text} ({kind})\n{where}".rstrip()
        server = _SERVER.get()
        return f"{server}: {text}" if server else text


# The SDK's messages that end in a server's own words, as far as they are safe
# to keep: of a content type, not what follows the type.
_CONTENT_TYPE = re.compile(r"Unexpected content type:( [\w.+-]+/[\w.+-]+)?")
_CUT_SHORT = re.compile(r"Unknown SSE event|Session termination failed(: \d+$)?")
_SHORTEST_SECRET = 4
_SHORTEST_PART = 8


def _hide_values(servers: list[ServerConfig]) -> Callable[[str], str]:
    """Puts the name of a ${VAR} where a text has its value, as it is or
    percent-encoded, or a longer word of it, as of "Bearer TOKEN". Not of the
    shortest, which are part of much else."""
    names: dict[str, str] = {}
    for server in servers:
        for name, value in server.variables.items():
            if len(value.strip()) >= _SHORTEST_SECRET:
                names.setdefault(value.strip(), f"${{{name}}}")
            for part in value.split():
                if len(part) >= _SHORTEST_PART:
                    names.setdefault(part, f"${{{name}}}")
    if not names:
        return lambda text: text

    def form(char: str) -> str:
        encoded = quote(char.encode("utf-8", "surrogatepass"), safe="")
        if encoded == char:
            return re.escape(char)
        return f"(?:{re.escape(encoded)}|{re.escape(char)})"

    # The longest first, as one can be a part of another.
    values = sorted(names, key=len, reverse=True)
    pattern = "|".join(f"({''.join(map(form, value))})" for value in values)
    found = re.compile(pattern, re.IGNORECASE)
    return lambda text: found.sub(lambda m: names[values[(m.lastindex or 1) - 1]], text)


def _hide_addresses(text: str) -> str:
    # From the start of a word only, or a long one takes minutes.
    address = r"(?<![a-z0-9+.-])[a-z0-9+.-]+://\S+"
    return re.sub(address, "(address not shown)", text, flags=re.IGNORECASE)


def _kinds(error: ValidationError) -> str:
    """What did not fit, in pydantic's names for it: "list_type, missing"."""
    return ", ".join(sorted({e["type"] for e in error.errors(include_input=False)}))


def _first(exc: BaseException | None) -> BaseException | None:
    """The first error inside the task groups that anyio wraps errors in."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


def _quiet_libraries(errlog: TextIO, servers: list[ServerConfig]) -> None:
    """Send the SDK's warnings to the debug log, not the terminal.

    Left alone, an error it logs (such as "OAuth flow error" with its
    traceback) is printed under the reply. Only warnings and errors are
    kept: the SDK's and httpx2's requests are not, so no URL with a code in
    it reaches the log. The SDK's session logs as "client".
    """
    # It names the server's host, on the terminal, and is about the SDK's own use.
    warnings.filterwarnings("ignore", category=MCPDeprecationWarning)
    formatter = _NoSecrets(servers)
    for name in ("mcp", "client", "httpx2", "httpcore2"):
        logger = logging.getLogger(name)
        if old := _LOG_HANDLERS.pop(name, None):
            logger.removeHandler(old)
        handler = logging.StreamHandler(errlog)
        handler.setFormatter(formatter)
        handler.setLevel(logging.WARNING)
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
        logger.propagate = False
        _LOG_HANDLERS[name] = handler


# What each list of names in an entry does, for a name that matches no tool.
_LISTS = {
    "tools": "nothing is offered for it",
    "read_only": "no tool runs without asking for it",
    "always_ask": "no tool is held back for it in auto mode",
    "drafts": "nothing is let through as a draft for it once someone else's "
    "text is in the conversation",
    "from_others": "no result is marked as someone else's text for it",
}


def unknown_names(config: ServerConfig, offered: list[str]) -> list[str]:
    """One notice for each name in an entry's `tools`, `read_only`,
    `always_ask`, `drafts` or `from_others` that is not a tool the server has.

    The names are matched exactly, so one that is off by a prefix does
    nothing, and says nothing either: a tool the entry meant to hold back
    would run in auto mode. Home Assistant's own names changed that way, from
    HassTurnOn to intent__HassTurnOn.
    """
    notices: list[str] = []
    lists: dict[str, Iterable[str]] = {
        "tools": config.tools or [],
        "read_only": config.read_only,
        "always_ask": config.always_ask,
        "drafts": config.drafts,
        "from_others": config.from_others,
    }
    for key, names in lists.items():
        for name in sorted(set(names) - set(offered)):
            close = _closest(name, offered)
            notices.append(
                f"MCP server {config.name}: `{key}` in its entry names {name!r}, "
                f"which is not one of its tools, so {_LISTS[key]}."
                + (f" Did you mean {close!r}?" if close else "")
                + " `hearth --doctor` lists its tools."
            )
    return notices


def unknown_arguments(
    config: ServerConfig, schemas: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """One notice for each argument an `unless` names that its tool does not
    take: no call can give it, so the tool goes on asking every time.

    The schema is read as `McpTool.spared` reads it, with its references put
    in place, so the notice says what the tool does."""
    notices: list[str] = []
    for tool, rule in sorted(config.ask_unless.items()):
        if tool not in schemas:
            continue  # `unknown_names` has said so
        takes = prepare_schema(dict(schemas[tool])).get("properties")
        for argument in sorted(
            set(rule) - set(takes if isinstance(takes, dict) else {})
        ):
            notices.append(
                f"MCP server {config.name}: `unless` for {tool!r} names the "
                f"argument {argument!r}, which that tool does not take, so it "
                "asks every time."
            )
    return notices


def _closest(name: str, offered: list[str]) -> str | None:
    """The server's tool a name most likely meant: the one that ends with it
    after a prefix, else the nearest spelling."""
    lower = name.lower()
    ends = [
        tool
        for tool in offered
        if tool.lower().endswith(lower) and not tool[: -len(name)][-1:].isalnum()
    ]
    if len(ends) == 1:
        return ends[0]
    near = difflib.get_close_matches(name, offered, n=1, cutoff=0.8)
    return near[0] if near else None


# The SDK's errors that go on to give what the browser came back with, which
# anything that can reach the listener may have written.
_REDIRECT_ERRORS = ("State parameter mismatch", "Authorization response iss mismatch")
# What the SDK says of an HTTP error that came with no MCP message.
_ERROR_PAGE = "Server returned an error response"
# The codes of the errors that the SDK makes up from what a server sent.
_SDK_CODES = (mcp_types.INVALID_REQUEST, mcp_types.PARSE_ERROR)
# The SDK's errors that quote the address a server gave. That can hold the value
# of a ${VAR} in the url: a server often repeats the path it was asked for.
_REDIRECT = re.compile(
    r"Redirect to \S+ not followed(: it would downgrade|; use that URL)"
)
_ELSEWHERE = re.compile(r"Protected resource \S+ does not match expected http")
_OTHER_ISSUER = "Authorization server metadata issuer mismatch: "
# And those that quote its answer, in pydantic's words.
_ANSWER_ERRORS = re.compile(
    r"Failed to parse (JSON response|SSE message): \d+ validation errors? for "
)
# How the SDK's errors begin, by their code, for any other answer to a call that it
# could not use, and what to say in their place: some go on in the server's words.
_NOT_USABLE = {
    mcp_types.INVALID_REQUEST: {
        "server answered a request with 202 Accepted": "it sent no answer (HTTP 202)",
        "Unexpected content type: text/html": "the answer was a web page, as from a "
        "proxy or a sign-in",
        "Unexpected content type: ": "the answer was not of a type that MCP uses",
    },
    mcp_types.CONNECTION_CLOSED: {
        "SSE stream failed: Server-sent event exceeded": "the answer was too large",
        "SSE stream failed: ": "the answer was not a proper event stream",
    },
    mcp_types.PARSE_ERROR: {
        "Server response contains undecodable text": "the answer has text that cannot "
        "be read",
    },
}


def _not_usable(exc: MCPError, config: ServerConfig) -> str:
    """What to say of an answer to a call that the SDK could not use, or "" for any
    other error: one in words not known here counts as the server's own."""
    # The last is for a program's answer, and the others are for one from the web.
    if bool(config.command) != (exc.code == mcp_types.PARSE_ERROR):
        return ""
    known = _NOT_USABLE.get(exc.code, {})
    return next((why for said, why in known.items() if str(exc).startswith(said)), "")


def _in_own_words(text: str, config: ServerConfig) -> str:
    """What to say in place of an error of the SDK's that quotes what a server
    sent, or "" for any other. A server's own error is none of them."""
    if _ANSWER_ERRORS.match(text):
        return "the answer was not an MCP message"
    if not config.has_variable("url"):
        return ""
    if text.startswith(_OTHER_ISSUER):
        return (
            "its sign-in service gives another address for itself than the one it "
            "was asked at. The two are not shown, as the url in its entry has a "
            "${VAR} in it"
        )
    if _REDIRECT.match(text) or _ELSEWHERE.match(text):
        return (
            "it says that it is at another address than the url in its entry. That "
            "address is not shown, as the url has a ${VAR} in it"
        )
    return ""


def _without_values(text: str, config: ServerConfig) -> str:
    """An MCPError's text, without what the entry's ${VAR}s stand for if it is
    one of the SDK's own that repeats what a server sent. A server's own error
    stays as it is."""
    kind = _CONTENT_TYPE.match(text)
    if kind and config.has_variable("url"):
        text = kind[0]
    if kind or _REDIRECT.match(text):
        return _hide_values([config])(text)
    return text


def describe(exc: BaseException, state: ServerState | None = None) -> str:
    """One line for why a server failed. Never a header's or a token's value."""
    exc = _first(exc) or exc
    if isinstance(exc, OSError) and state and exc.filename in state.written:
        exc.filename = state.written[exc.filename]
    if isinstance(exc, LoginNeeded | LoginRefused):
        return str(exc)
    if isinstance(exc, FileNotFoundError):
        return f"cannot run {exc.filename or 'its command'}: not found"
    if isinstance(exc, httpx2.HTTPStatusError):
        return f"it answered HTTP {exc.response.status_code}"
    if isinstance(exc, httpx2.ConnectError):
        return "cannot connect to it"
    if isinstance(exc, httpx2.RemoteProtocolError):
        # Its text can quote the line it could not read.
        return "it closed the connection too early, or its answer is not proper HTTP"
    if isinstance(exc, httpx2.InvalidURL):
        # Its text quotes a piece of the url, which can be of a password in it.
        return (
            "the url in its entry is not valid. In a password in it, write / as "
            "%2F, # as %23 and ? as %3F"
        )
    if isinstance(exc, httpx2.LocalProtocolError):
        # Its text quotes the header it could not send, a token's among them.
        return "the request could not be sent: check the headers in its entry"
    if isinstance(exc, OAuthRegistrationError):
        # The status, and the error code: see _Provider.
        return (
            f"it would not register Hearth as a client ({str(exc).strip()}). "
            "Where a server registers no clients, its entry needs a "
            '`client_id`: for Home Assistant, "http://127.0.0.1"'
        )
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    if isinstance(exc, OAuthFlowError) and text.startswith(_REDIRECT_ERRORS):
        text = text.partition(":")[0]
    if state and (not isinstance(exc, MCPError) or exc.code in _SDK_CODES):
        if said := _in_own_words(text, state.config):
            return said
        if isinstance(exc, MCPError):
            text = _without_values(text, state.config)
        else:
            text = _hide_values([state.config])(text)
            if state.config.has_variable("url"):
                text = _hide_addresses(text)
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__
