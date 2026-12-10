"""MCP servers for the tests, written with the SDK's own server classes.

`python tests/mcp_servers.py` runs the test server over stdio. `http_server`
runs it over Streamable HTTP on a local port, with or without a fake OAuth
authorization server in front of it.
"""

from __future__ import annotations

import os
import secrets
import socket
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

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
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from mcp.shared.exceptions import MCPError
from pydantic import BaseModel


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

    return server


# -- a fake OAuth authorization server ------------------------------------------


class OAuthServer:
    """Signs in anyone at once: authorize redirects straight back with a code."""

    def __init__(self, token_lifetime: int = 3600) -> None:
        self.token_lifetime = token_lifetime
        self.clients: dict[str, OAuthClientInformationFull] = {}
        self.codes: dict[str, AuthorizationCode] = {}
        self.access: dict[str, AccessToken] = {}
        self.refresh: dict[str, RefreshToken] = {}
        self.refreshed = 0
        self.denied = False

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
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
        return construct_redirect_uri(
            str(params.redirect_uri), code=code, state=params.state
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
        for token in self.access.values():
            token.expires_at = int(time.time()) - 10

    def _issue(
        self, client_id: str, scopes: list[str], resource: str | None
    ) -> OAuthToken:
        access, refresh = secrets.token_hex(16), secrets.token_hex(16)
        self.access[access] = AccessToken(
            token=access,
            client_id=client_id,
            scopes=scopes,
            expires_at=int(time.time()) + self.token_lifetime,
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
    app = make_server(auth, base).streamable_http_app()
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


if __name__ == "__main__":
    make_server().run("stdio")
    sys.exit(0)
