"""MCP servers for the tests, written with the SDK's own server classes.

`python tests/mcp_servers.py` runs the test server over stdio. `http_server`
runs it over Streamable HTTP on a local port, with or without a fake OAuth
authorization server in front of it.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Literal
from urllib.parse import urlsplit

import mcp_types as types
from mcp.server import MCPServer
from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    RefreshToken,
    construct_redirect_uri,
)
from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions
from mcp.server.mcpserver import Context
from mcp.shared.auth import (
    InvalidRedirectUriError,
    OAuthClientInformationFull,
    OAuthToken,
)
from mcp.shared.exceptions import MCPError
from pydantic import AnyUrl, BaseModel


class Point(BaseModel):
    x: int
    y: int


def make_server(
    auth: OAuthServer | None = None, url: str = "http://127.0.0.1"
) -> MCPServer:
    kwargs: dict[str, Any] = {}
    if auth is not None:
        kwargs = {
            "auth_server_provider": auth,
            "auth": AuthSettings(
                issuer_url=url,  # type: ignore[arg-type]
                resource_server_url=f"{url}/mcp",  # type: ignore[arg-type]
                client_registration_options=ClientRegistrationOptions(enabled=True),
                validate_token_resource=True,
            ),
        }
    server = MCPServer("test", **kwargs)

    @server.tool(annotations=types.ToolAnnotations(read_only_hint=True))
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    @server.tool()
    def echo(text: str) -> str:
        """Say the text back."""
        return f"echo: {text}"

    @server.tool()
    def fail(why: str) -> str:
        """Fail with the reason given."""
        raise ValueError(why)

    @server.tool()
    def comment() -> str:
        """Comment on an issue that is closed: an error with the code the SDK
        also gives a dropped connection."""
        raise MCPError(-32000, "Cannot comment: the issue is closed")

    @server.tool()
    def die() -> str:
        """End the server's process."""
        os._exit(3)

    @server.tool()
    async def slow(seconds: float) -> str:
        """Answer after some seconds."""
        import anyio

        await anyio.sleep(seconds)
        return "done"

    @server.tool(annotations=types.ToolAnnotations(destructive_hint=True))
    def unlock(door: str) -> str:
        """Unlock a door."""
        return f"{door} unlocked"

    @server.tool()
    def distance(start: Point, end: Point) -> float:
        """Distance between two points."""
        return float(((start.x - end.x) ** 2 + (start.y - end.y) ** 2) ** 0.5)

    @server.tool()
    def picture() -> list[Any]:
        """A picture and a caption."""
        return [
            types.ImageContent(
                type="image", data="iVBORw0KGgo=", mime_type="image/png"
            ),
            types.TextContent(type="text", text="a cat"),
        ]

    @server.tool()
    async def grow(ctx: Context) -> str:
        """Add a tool named extra, and tell the client its tools changed."""

        @server.tool()
        def extra() -> str:
            """A tool added later."""
            return "extra"

        await ctx.notify_tools_changed()
        return "grown"

    @server.tool()
    async def send(
        to: str, ctx: Context
    ) -> types.CallToolResult | types.InputRequiredResult:
        """Send a message once the user approves, asking the way Google's
        mail server does: the call comes back as a question, and is made
        again with the answer."""
        answers = ctx.input_responses
        if not answers:
            return types.InputRequiredResult(
                input_requests={
                    "approval_choice": types.ElicitRequest(
                        params=types.ElicitRequestFormParams(
                            message=f"**Send email**\nTo: {to}\x1b[2J",
                            requested_schema=APPROVAL_SCHEMA,
                        )
                    )
                },
                request_state=f"send:{to}",
            )
        answer = answers["approval_choice"]
        assert isinstance(answer, types.ElicitResult)
        assert ctx.request_state == f"send:{to}"
        choice = (answer.content or {}).get("approval_choice")
        if answer.action == "accept" and str(choice).startswith("ALLOW"):
            return _text(f"sent to {to} ({choice})")
        return _text(f"UserDeniedAction: {answer.action}", error=True)

    @server.tool()
    def can_ask(ctx: Context) -> bool:
        """Whether the client said it can put a question to its user."""
        capabilities = ctx.client_capabilities
        return capabilities is not None and capabilities.elicitation is not None

    @server.tool()
    async def colour(ctx: Context) -> str:
        """Ask for a colour, the way servers asked before 2026: as a request
        of the server's own in the middle of the call."""
        answer = await ctx.elicit("Which colour?", Colour)
        if answer.action != "accept":
            return answer.action
        return f"{answer.data.colour}, loud: {answer.data.loud}"

    @server.tool()
    async def page(ctx: Context) -> str:
        """Ask the user to open a web page."""
        answer = await ctx.elicit_url("Sign in", "https://example.com/in", "1")
        return answer.action

    @server.tool()
    async def nested(
        ctx: Context,
    ) -> types.CallToolResult | types.InputRequiredResult:
        """Ask with a form the protocol does not allow."""
        if answers := ctx.input_responses:
            answer = answers["q"]
            assert isinstance(answer, types.ElicitResult)
            return _text(answer.action)
        schema = {"type": "object", "properties": {"who": {"type": "object"}}}
        return types.InputRequiredResult(
            input_requests={
                "q": types.ElicitRequest(
                    params=types.ElicitRequestFormParams(
                        message="Who?", requested_schema=schema
                    )
                )
            }
        )

    @server.tool()
    async def work(
        steps: list[str], ctx: Context
    ) -> types.CallToolResult | types.InputRequiredResult:
        """Answer each request of the one call with the next step: "working",
        "ask", "refuse", "fail" or "done"."""
        at = int(ctx.request_state or 0)
        if steps[at] == "refuse":
            raise MCPError(types.INVALID_REQUEST, "Invalid or expired requestState")
        if steps[at] in ("fail", "done"):
            return _text(steps[at], error=steps[at] == "fail")
        form = types.ElicitRequestFormParams(
            message="Go on?", requested_schema=APPROVAL_SCHEMA
        )
        asks = {"q": types.ElicitRequest(params=form)} if steps[at] == "ask" else None
        return types.InputRequiredResult(input_requests=asks, request_state=str(at + 1))

    return server


# The form Google's servers ask with before a tool that sends: one choice,
# with the labels beside the values.
APPROVAL_SCHEMA = {
    "type": "object",
    "required": ["approval_choice"],
    "properties": {
        "approval_choice": {
            "type": "string",
            "title": "Approval choice",
            "enum": ["ALLOW_ONCE", "DENY_ONCE", "ALLOW_TOOL_ALWAYS"],
            "enumNames": ["Allow once", "Deny", "Always allow this tool"],
        }
    },
}


class Colour(BaseModel):
    colour: Literal["red", "green"]
    loud: bool = False


def _text(text: str, error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)], is_error=error
    )


# -- a fake OAuth authorization server ------------------------------------------


class HouseClient(OAuthClientInformationFull):
    """A client as Home Assistant knows one: nobody registered it, its ID is an
    address, and the browser is sent back only to that address, port included."""

    def validate_redirect_uri(self, redirect_uri: AnyUrl | None) -> AnyUrl:
        ours, theirs = urlsplit(self.client_id or ""), urlsplit(str(redirect_uri))
        if redirect_uri is None or ours[:2] != theirs[:2]:
            raise InvalidRedirectUriError("Invalid redirect URI")
        return redirect_uri


# Who a request without a token is, to a server that answers it all the same.
ANYONE = "anyone"


class DesktopClient(OAuthClientInformationFull):
    """A client the user made in the sign-in service's own console, with a
    secret: the browser is sent back to any port of this machine (RFC 8252)."""

    def validate_redirect_uri(self, redirect_uri: AnyUrl | None) -> AnyUrl:
        if redirect_uri is None or redirect_uri.host != "127.0.0.1":
            raise InvalidRedirectUriError("Invalid redirect URI")
        return redirect_uri


class OAuthServer:
    """Signs in anyone at once: authorize redirects straight back with a code.

    With `house`, it is laid out the way Home Assistant 2026.12 is: clients
    are not registered (see HouseClient), and sign-in and tokens are under
    /auth, which only its own description of itself says.

    With `open_list`, it answers anything but a tool call without a sign-in,
    as Google's Gmail and Calendar servers do (#167).

    With `google`, it describes itself the way those servers do: the MCP
    server lists every scope it has (GOOGLE_SCOPES), and names the sign-in
    service with a slash after its address, which the service's own
    description, and the `iss` its redirect carries, leave out.

    With `offline`, the sign-in service lists `offline_access`, as services
    built on OpenID Connect do.

    `desktop_client` adds a client with a secret, as a user makes one for
    Google: a renewal under another secret is refused with 401
    `invalid_client`. `end_sign_ins` has every renewal refused with 400
    `invalid_grant`. While `renewal_answer` is set, a renewal gets that status
    and body in place of an answer of the server's own. So does the last step of
    a sign-in with `code_answer`, and a client's registration with
    `registration_answer`.
    """

    def __init__(
        self,
        token_lifetime: int = 3600,
        house: bool = False,
        open_list: bool = False,
        google: bool = False,
        offline: bool = False,
    ) -> None:
        self.token_lifetime = token_lifetime
        self.house = house
        self.open_list = open_list
        self.google = google
        self.offline = offline
        self.issuer = ""
        self.clients: dict[str, OAuthClientInformationFull] = {}
        self.codes: dict[str, AuthorizationCode] = {}
        self.access: dict[str, AccessToken] = {}
        self.refresh: dict[str, RefreshToken] = {}
        self.refreshed = 0
        self.denied = False
        self.renewal_answer: tuple[int, bytes] | None = None
        self.code_answer: tuple[int, bytes] | None = None
        self.registration_answer: tuple[int, bytes] | None = None

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        if self.house:
            parts = urlsplit(client_id)
            if parts.scheme not in {"http", "https"} or not parts.netloc:
                return None
            return HouseClient(
                client_id=client_id,
                redirect_uris=[client_id],  # type: ignore[list-item]
                token_endpoint_auth_method="none",
            )
        return self.clients.get(client_id)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        assert client_info.client_id is not None
        self.clients[client_info.client_id] = client_info

    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        if self.denied:
            return construct_redirect_uri(
                str(params.redirect_uri), error="access_denied", state=params.state
            )
        code = secrets.token_urlsafe(16)
        assert client.client_id is not None
        self.codes[code] = AuthorizationCode(
            code=code,
            scopes=params.scopes or [],
            expires_at=time.time() + 300,
            client_id=client.client_id,
            code_challenge=params.code_challenge,
            redirect_uri=params.redirect_uri,
            redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
            resource=params.resource,
        )
        iss = {"iss": self.issuer} if self.google else {}
        return construct_redirect_uri(
            str(params.redirect_uri), code=code, state=params.state, **iss
        )

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        return self.codes.get(authorization_code)

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        del self.codes[authorization_code.code]
        return self._issue(authorization_code.client_id, authorization_code.scopes,
                           authorization_code.resource)  # fmt: skip

    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> RefreshToken | None:
        return self.refresh.get(refresh_token)

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: RefreshToken,
        scopes: list[str],
    ) -> OAuthToken:
        self.refreshed += 1
        del self.refresh[refresh_token.token]
        return self._issue(refresh_token.client_id, scopes or refresh_token.scopes,
                           refresh_token.resource)  # fmt: skip

    async def load_access_token(self, token: str) -> AccessToken | None:
        found = self.access.get(token)
        if found and found.expires_at and found.expires_at < time.time():
            return None
        return found

    async def revoke_token(self, token: Any) -> None:
        pass

    def expire_all(self) -> None:
        """Every sign-in's access token runs out. The one `_open_list` answers
        anyone with is not a sign-in's."""
        for token in self.access.values():
            if token.client_id != ANYONE:
                token.expires_at = int(time.time()) - 10

    def end_sign_ins(self) -> None:
        self.refresh.clear()

    def desktop_client(self, client_id: str, client_secret: str) -> None:
        self.clients[client_id] = DesktopClient(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uris=["http://127.0.0.1"],  # type: ignore[list-item]
            token_endpoint_auth_method="client_secret_post",
        )

    def _issue(
        self, client_id: str, scopes: list[str], resource: str | None
    ) -> OAuthToken:
        access, refresh = secrets.token_hex(16), secrets.token_hex(16)
        self.access[access] = AccessToken(
            token=access,
            client_id=client_id,
            scopes=scopes,
            # Rounded up: a client counts the lifetime from the answer, so a
            # token must not run out here before it does there.
            expires_at=math.ceil(time.time()) + self.token_lifetime,
            resource=resource,
        )
        self.refresh[refresh] = RefreshToken(
            token=refresh, client_id=client_id, scopes=scopes, resource=resource
        )
        return OAuthToken(
            access_token=access,
            token_type="Bearer",
            expires_in=self.token_lifetime,
            refresh_token=refresh,
            scope=" ".join(scopes) or None,
        )


# -- running over HTTP ----------------------------------------------------------


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def http_server(auth: OAuthServer | None = None) -> Iterator[str]:
    """The test server over Streamable HTTP; yields its URL."""
    import uvicorn

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    app: Any = make_server(auth, base).streamable_http_app()
    if auth is not None:
        app = _answers(app, auth)
    if auth is not None and auth.house:
        app = _house_addresses(app, base)
    if auth is not None and auth.open_list:
        app = _open_list(app, auth, base)
    if auth is not None and (auth.google or auth.offline):
        auth.issuer = base
        app = _descriptions(app, auth, base)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("the test server did not start")
        time.sleep(0.02)
    try:
        yield f"{base}/mcp"
    finally:
        server.should_exit = True
        thread.join(10)


def _note(server: RestartingServer) -> Callable[..., Any]:
    def note(text: str) -> str:
        """Write something down."""
        server.ran.append(text)
        return f"noted {text}"

    return note


class RestartingServer:
    """A server over Streamable HTTP that stops, and starts again at the same
    address (#391). `ran` has every call of `note` that it ran, `opened` counts
    the connections that clients have opened to it, and `asked` all requests.

    While `refuse` is set, it answers all of them with that HTTP status. What it
    answers to a session it forgot is `no_session`: as plain text with a code of
    0. At the path /moved it answers `moved`, a redirect to its address.
    `tools` are those it has when it starts next. To `forget` is to end the
    sessions it has, as it does with one that expires. With `lose`, a call of a
    tool is run, and then its answer is lost: "answer" gives a 404 in its place,
    "busy" does so too and refuses what comes next, "session" forgets the session
    once the answer is sent, and "server" stops without one.
    """

    def __init__(self) -> None:
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.ran: list[str] = []
        self.opened = self.asked = self.refuse = 0
        self.tools: dict[str, Callable[..., Any]] = {"note": _note(self)}
        self.lose = ""
        self.moved = 307
        self.no_session = (404, types.INVALID_REQUEST, "Session not found")
        self._known: set[bytes] = set()
        self._forgotten: set[bytes] = set()
        self._running: tuple[Any, threading.Thread] | None = None

    def __enter__(self) -> RestartingServer:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def start(self) -> None:
        import uvicorn

        self.mcp = MCPServer("test")
        for name, tool in self.tools.items():
            self.mcp.add_tool(tool, name=name)
        config = uvicorn.Config(
            self._watched(self.mcp.streamable_http_app()),
            host="127.0.0.1",
            port=self.port,
            log_level="critical",
            timeout_graceful_shutdown=0,
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started:
            if time.monotonic() > deadline or not thread.is_alive():
                raise RuntimeError("the test server did not start")
            time.sleep(0.02)
        self._running = server, thread

    def stop(self) -> None:
        if self._running is not None:
            server, thread = self._running
            self._running = None
            server.should_exit = True
            thread.join(10)

    def restart(self) -> None:
        self.stop()
        self.start()

    def forget(self) -> None:
        self._forgotten |= self._known

    async def _no_session(self, send: Any) -> None:
        status, code, message = self.no_session
        if not code:
            await _answer(send, status, message.encode(), b"text/plain")
            return
        error = {"code": code, "message": message}
        body = json.dumps({"jsonrpc": "2.0", "id": None, "error": error}).encode()
        await _answer(send, status, body, b"application/json")

    def _watched(self, app: Any) -> Any:
        async def wrapped(scope: Any, receive: Any, send: Any) -> None:
            if scope["type"] != "http":
                await app(scope, receive, send)
                return
            if scope["path"] == "/moved":
                headers = [(b"location", b"/mcp"), (b"content-length", b"0")]
                start = {"type": "http.response.start", "status": self.moved}
                await send({**start, "headers": headers})
                await send({"type": "http.response.body", "body": b""})
                return
            self.asked += 1
            if self.refuse:
                await _answer(send, self.refuse, b"", b"text/plain")
                return
            session = dict(scope["headers"]).get(b"mcp-session-id")
            if session in self._forgotten:
                await self._no_session(send)
                return
            if session:
                self._known.add(session)
            method = None
            if scope["method"] == "POST":
                body, receive = await _read_body(receive)
                method = json.loads(body).get("method")
            self.opened += method in {"initialize", "server/discover"}
            if method != "tools/call" or not self.lose:
                await app(scope, receive, send)
                return
            how, self.lose = self.lose, ""

            async def nobody(message: Any) -> None:
                pass

            await app(scope, receive, send if how == "session" else nobody)
            if how == "session":
                self.forget()
            elif how in {"answer", "busy"}:
                self.refuse = 503 if how == "busy" else 0
                await self._no_session(send)
            else:
                assert self._running is not None
                [running, _] = self._running
                running.should_exit = True
                for connection in list(running.server_state.connections):
                    connection.transport.abort()

        return wrapped


# A server over stdio without the SDK, which takes 2 seconds to import. It adds
# a line to the file it is given as it starts, and then, as the second argument
# says, ends at once, ends at a call, says nothing at all, answers a call with half
# an emoji, or runs as it should. One that says nothing goes on adding lines.
PROGRAM = """
import json, sys, time
def line():
    with open(sys.argv[1], "a") as file:
        file.write("started\\n")
line()
if sys.argv[2] == "ends":
    sys.exit(3)
while sys.argv[2] == "silent":
    time.sleep(0.05)
    line()
for text in sys.stdin:
    asked = json.loads(text)
    if "id" not in asked:
        continue
    if asked["method"] == "tools/call" and sys.argv[2] == "ends at a call":
        sys.exit(3)
    tool = {"name": "note", "inputSchema": {"type": "object"}}
    said = "\\ud83d" if sys.argv[2] == "half an emoji" else "noted"
    result = {
        "initialize": {
            "protocolVersion": "2025-11-25",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "program", "version": "1"},
        },
        "tools/list": {"tools": [tool]},
        "tools/call": {"content": [{"type": "text", "text": said}]},
    }.get(asked["method"])
    answer = {"jsonrpc": "2.0", "id": asked["id"]}
    if result is None:
        answer["error"] = {"code": -32601, "message": "Method not found"}
    else:
        answer["result"] = result
    print(json.dumps(answer), flush=True)
"""


async def _read_body(receive: Any) -> tuple[bytes, Any]:
    """A request's body, and a `receive` that gives it to the app again."""
    received: list[Any] = []
    body, more = b"", True
    while more:
        message = await receive()
        received.append(message)
        body += message.get("body", b"")
        more = message.get("more_body", False)

    async def replay() -> Any:
        return received.pop(0) if received else await receive()

    return body, replay


async def _answer(send: Any, status: int, body: bytes, kind: bytes) -> None:
    headers = [(b"content-type", kind), (b"content-length", b"%d" % len(body))]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


def _answers(app: Any, auth: OAuthServer) -> Any:
    """`auth.renewal_answer`, `code_answer` and `registration_answer`, each while
    it is set, in place of the server's own answer."""

    async def wrapped(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope["path"] in {"/token", "/register"}:
            body, receive = await _read_body(receive)
            if scope["path"] == "/register":
                answer = auth.registration_answer
            elif b"grant_type=refresh_token" in body:
                answer = auth.renewal_answer
            else:
                answer = auth.code_answer
            if answer:
                await _answer(send, *answer, b"application/json")
                return
        await app(scope, receive, send)

    return wrapped


def _open_list(app: Any, auth: OAuthServer, base: str) -> Any:
    """A request without a token, but for a tool call, let through as if it
    had one: the server answers it, and refuses only the call."""
    anyone = auth._issue(ANYONE, [], f"{base}/mcp").access_token

    async def wrapped(scope: Any, receive: Any, send: Any) -> None:
        headers = scope.get("headers", [])
        if scope["type"] != "http" or any(k == b"authorization" for k, _ in headers):
            await app(scope, receive, send)
            return
        body, replay = await _read_body(receive)
        try:
            method = json.loads(body).get("method") if body else None
        except (ValueError, AttributeError):
            method = None
        if method != "tools/call":
            token = (b"authorization", f"Bearer {anyone}".encode())
            scope = {**scope, "headers": [*headers, token]}
        await app(scope, replay, send)

    return wrapped


GOOGLE_SCOPES = ["read", "write", "everything"]


def _descriptions(app: Any, auth: OAuthServer, base: str) -> Any:
    """The SDK's descriptions of the server and its sign-in, changed to be
    laid out as Google's are, or to list `offline_access`."""

    def resource(about: dict[str, Any]) -> dict[str, Any]:
        if not auth.google:
            return about
        return {
            **about,
            "authorization_servers": [f"{base}/"],
            "scopes_supported": GOOGLE_SCOPES,
        }

    def service(about: dict[str, Any]) -> dict[str, Any]:
        assert about["issuer"] == base
        if auth.offline:
            about = {**about, "scopes_supported": ["offline_access"]}
        if not auth.google:
            return about
        return {**about, "authorization_response_iss_parameter_supported": True}

    changes = {
        "/.well-known/oauth-protected-resource/mcp": resource,
        "/.well-known/oauth-authorization-server": service,
    }

    async def wrapped(scope: Any, receive: Any, send: Any) -> None:
        change = changes.get(scope["path"]) if scope["type"] == "http" else None
        if change is None:
            await app(scope, receive, send)
            return
        start: dict[str, Any] = {}
        body = b""

        async def keep(message: Any) -> None:
            nonlocal body
            if message["type"] == "http.response.start":
                start.update(message)
            else:
                body += message.get("body", b"")

        await app(scope, receive, keep)
        if start["status"] == 200:
            body = json.dumps(change(json.loads(body))).encode()
        headers = [(k, v) for k, v in start["headers"] if k != b"content-length"]
        headers.append((b"content-length", b"%d" % len(body)))
        await send({**start, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    return wrapped


def _house_addresses(app: Any, base: str) -> Any:
    """Home Assistant's addresses in front of the SDK's: sign-in and tokens
    under /auth, nothing at the SDK's own places, and no registration."""
    about = {
        "issuer": base,
        "authorization_endpoint": f"{base}/auth/authorize",
        "token_endpoint": f"{base}/auth/token",
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "token_endpoint_auth_methods_supported": ["none"],
        "client_id_metadata_document_supported": True,
        "code_challenge_methods_supported": ["S256"],
        "response_types_supported": ["code"],
    }

    async def wrapped(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            path = scope["path"]
            if path == "/.well-known/oauth-authorization-server":
                body = json.dumps(about).encode()
                await _answer(send, 200, body, b"application/json")
                return
            if path in {"/authorize", "/token", "/register"}:
                await _answer(send, 404, b"404: Not Found", b"text/plain")
                return
            if path in {"/auth/authorize", "/auth/token"}:
                path = path.removeprefix("/auth")
                scope = {**scope, "path": path, "raw_path": path.encode()}
        await app(scope, receive, send)

    return wrapped


if __name__ == "__main__":
    make_server().run("stdio")
    sys.exit(0)
