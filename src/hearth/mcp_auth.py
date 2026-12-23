"""Signing in to MCP servers that use OAuth (#159). Needs the `mcp` extra.

The SDK's OAuthClientProvider runs the flow: discovery, client registration,
PKCE and refresh. Hearth gives it three things:

- where tokens are kept: the operating system's keyring where there is one
  (Windows Credential Manager, the macOS Keychain, the Secret Service on a
  Linux desktop), otherwise a file readable by the user only;
- how the login page is shown: the browser, with the URL printed too, as
  from WSL the browser may not open;
- how the redirect is caught: a one-shot listener on 127.0.0.1.

Logging in needs a terminal, so only `hearth mcp login NAME` does it.
`hearth`, `-p` and `serve` use the tokens saved then, and say which command
to run when there are none. When they cannot be refreshed, they say why, and
what helps: a new login does not help against a wrong client secret.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import threading
import time
import webbrowser
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx2
from mcp.client.auth import OAuthClientProvider
from mcp.client.auth.utils import (
    build_oauth_authorization_server_metadata_discovery_urls,
    issuers_match,
)
from mcp.shared.auth import (
    AuthorizationCodeResult,
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthMetadata,
    OAuthToken,
)

from . import __version__
from .mcp_config import ServerConfig

KEYRING_SERVICE = "hearth-mcp"
# How long the listener waits for the browser to come back.
LOGIN_TIMEOUT = 300.0
CALLBACK_PATH = "/callback"
_DONE_PAGE = (
    b"<!doctype html><meta charset=utf-8><title>Hearth</title>"
    b"<p>Signed in. You can close this page and go back to the terminal.</p>"
)
_FAILED_PAGE = (
    b"<!doctype html><meta charset=utf-8><title>Hearth</title>"
    b"<p>Sign-in did not finish. Go back to the terminal to see why.</p>"
)


class LoginNeeded(Exception):
    """The server needs a sign-in, which only `hearth mcp login` can do.

    reason: why the saved one was not renewed, and what to do about it (see
    `why_not_renewed`), where there was one.
    """

    def __init__(self, server: str, reason: str = "") -> None:
        super().__init__(reason or f"is not signed in: run `hearth mcp login {server}`")
        self.server = server


# -- a renewal that failed --------------------------------------------------------

# An OAuth error code: lower-case words with underscores between them, as every
# registered one is. What a service sends in its place is not shown, as it is
# someone else's text, and neither is its `error_description`.
_ERROR_CODE = re.compile(r"[a-z]{1,20}(?:_[a-z]{1,20}){1,4}")
# Codes, and statuses below 500, of a service that is down or busy.
_BUSY_CODES = {"server_error", "slow_down", "temporarily_unavailable"}
_BUSY_STATUSES = {408, 429}


@dataclass(frozen=True)
class FailedRenewal:
    """What the sign-in service answered in place of new tokens."""

    status: int
    code: str = ""  # its OAuth error code, or "" without one that can be shown

    @property
    def refused(self) -> bool:
        """Whether the service said no, rather than being down or busy. Some
        services say no with a code under HTTP 200."""
        if self.code in _BUSY_CODES or self.status in _BUSY_STATUSES:
            return False
        return 400 <= self.status < 500 or (self.status == 200 and bool(self.code))


async def what_failed(response: httpx2.Response) -> FailedRenewal:
    try:
        said = json.loads(await response.aread())
    except (httpx2.HTTPError, ValueError, RecursionError):
        said = None
    code = said.get("error") if isinstance(said, dict) else None
    if not isinstance(code, str) or not _ERROR_CODE.fullmatch(code):
        code = ""
    return FailedRenewal(response.status_code, code)


def why_not_renewed(server: ServerConfig, failed: FailedRenewal) -> str:
    """Why the saved sign-in was not renewed, and what to do about it. Names
    the entry's keys and the environment variables they come from, never a
    value."""
    said = f"HTTP {failed.status}" + (f", {failed.code}" if failed.code else "")
    login = f"run `hearth mcp login {server.name}`"
    if not failed.refused:
        return (
            "its sign-in could not be renewed for now: the sign-in service "
            f"answered {said}. Start Hearth again later"
        )
    if failed.code == "invalid_grant":
        return (
            "its sign-in has ended: the sign-in service does not renew it "
            f"({said}). To sign in again, {login}"
        )
    why = "its sign-in was not renewed: the sign-in service "
    about_client = failed.code in {"invalid_client", "unauthorized_client"}
    if server.client_id is None or is_this_machine(server.client_id):
        # No client of the user's own to check: Hearth registered itself, or
        # goes by its own address, and does so again at a login.
        why += "does not accept Hearth any more" if about_client else "refused"
        return f"{why} ({said}). To sign in again, {login}"
    sent, keys = "client ID", "`client_id`"
    if server.client_secret:
        sent, keys = "client ID or secret", "`client_id` and `client_secret`"
    why += f"does not accept the {sent} it was sent" if about_client else "refused"
    check = f"Check the {keys} in its entry in mcp.json"
    if names := server.client_variables:
        kind = "variable" if len(names) == 1 else "variables"
        check += f", and the environment {kind} {' and '.join(names)}"
    if failed.code == "invalid_client":
        return f"{why} ({said}). {check}. A new login would send the same, and fail"
    return f"{why} ({said}). {check}. If nothing is wrong there, {login}"


def auth_folder(home: Path) -> Path:
    return home / "mcp-auth"


# -- the keyring ------------------------------------------------------------------


def usable_keyring() -> Any | None:
    """The keyring backend to keep tokens in, or None to use the file.

    None counts when `keyring` is not installed or finds no backend (its
    fail and null backends), and for the plain-text backends of
    keyrings.alt, which are a file in disguise: Hearth's own file is no
    worse.
    """
    try:
        import keyring
        from keyring.backends import chainer, fail, null
    except ImportError:
        return None
    backend = keyring.get_keyring()
    if isinstance(backend, chainer.ChainerBackend):
        backends = [b for b in backend.backends if _real(b, fail, null)]
        return backend if backends else None
    return backend if _real(backend, fail, null) else None


def _real(backend: Any, fail: Any, null: Any) -> bool:
    if isinstance(backend, fail.Keyring | null.Keyring):
        return False
    return not type(backend).__module__.startswith("keyrings.alt")


def keyring_name(backend: Any | None) -> str:
    if backend is None:
        return ""
    return str(getattr(backend, "name", None) or type(backend).__name__)


# -- token storage ----------------------------------------------------------------


class TokenStore:
    """The SDK's TokenStorage for one server.

    The file, `<home>/mcp-auth/<server>.json`, is readable by the user only
    (0600, in a 0700 folder). It always holds the registered client, which is
    not secret, and holds the tokens too when there is no keyring or the
    keyring refused them (Windows Credential Manager takes about 2.5 KB).
    """

    def __init__(
        self,
        server: ServerConfig,
        home: Path,
        redirect_uri: str | None = None,
        keyring: Any | None = None,
        warn: Callable[[str], None] | None = None,
    ) -> None:
        self.server = server
        self.path = auth_folder(home) / f"{server.name}.json"
        self.redirect_uri = redirect_uri
        self.keyring = keyring
        self.warn = warn or (lambda text: None)
        # When the access token runs out, as a time.time(); the SDK does not
        # keep it, and without it would send an expired token rather than
        # refresh it first.
        self.expires_at: float | None = None
        # The last renewal of these tokens, if it failed, until one works or
        # there is a new sign-in. The provider sets it, and it is not saved.
        self.failed_renewal: FailedRenewal | None = None

    # The SDK's four methods.

    async def get_tokens(self) -> OAuthToken | None:
        saved = self.read_tokens()
        if saved is None:
            return None
        self.expires_at = saved.get("expires_at")
        try:
            return OAuthToken.model_validate(saved["tokens"])
        except (KeyError, ValueError):
            return None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self.save_tokens(tokens)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        if client_id := self.client_id():
            # A client the user registered themselves, as Google's and
            # Microsoft's sign-in services need. A loopback redirect may use
            # any port (RFC 8252).
            return OAuthClientInformationFull(
                client_id=client_id,
                client_secret=self.server.client_secret,
                redirect_uris=[self._redirect()],  # type: ignore[list-item]
                token_endpoint_auth_method=(
                    "client_secret_post" if self.server.client_secret else "none"
                ),
            )
        client = self._read_file().get("client")
        if not isinstance(client, dict):
            return None
        try:
            info = OAuthClientInformationFull.model_validate(client)
        except ValueError:
            return None
        # A client registered for another redirect port cannot be sent back to
        # this listener: register again. So too for what `save_tokens` keeps
        # for an entry that had a client ID and no longer has.
        uris = [str(uri) for uri in info.redirect_uris or []]
        if not info.client_id or (self.redirect_uri and self.redirect_uri not in uris):
            return None
        return info

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        data = self._read_file()
        data["client"] = client_info.model_dump(mode="json", exclude_none=True)
        self._write_file(data)

    # Hearth's own.

    def _redirect(self) -> str:
        return self.redirect_uri or f"http://127.0.0.1{CALLBACK_PATH}"

    def client_id(self) -> str | None:
        """The client ID to send: the entry's, or for `http://127.0.0.1` the
        address the sign-in comes back to.

        Home Assistant has no registered clients. It takes an address as the
        client ID, and sends the browser back only to that same address, port
        included. Hearth's listener picks its port at each sign-in, so the
        entry cannot name it: the port is added here, and kept with the
        tokens, since they can only be refreshed under the same client ID.
        """
        given = self.server.client_id
        if given is None or not is_this_machine(given):
            return given
        parts = urlsplit(self._redirect())
        return f"{parts.scheme}://{parts.netloc}/"

    def read_tokens(self) -> dict[str, Any] | None:
        """The saved tokens, from the keyring first and then the file."""
        if self.keyring is not None:
            try:
                text = self.keyring.get_password(KEYRING_SERVICE, self.server.name)
            except Exception:  # noqa: BLE001 - a locked or broken keyring
                text = None
            if text:
                with contextlib.suppress(ValueError):
                    saved = json.loads(text)
                    if isinstance(saved, dict):
                        return saved
        saved = self._read_file().get("tokens")
        return saved if isinstance(saved, dict) else None

    def save_tokens(self, tokens: OAuthToken) -> None:
        self.expires_at = (
            time.time() + tokens.expires_in if tokens.expires_in is not None else None
        )
        saved = {
            "tokens": tokens.model_dump(mode="json", exclude_none=True),
            "expires_at": self.expires_at,
        }
        before = self._read_file()
        data = dict(before)  # a copy, so what changes below shows against it
        if self.server.client_id and is_this_machine(self.server.client_id):
            # Where this sign-in came back to: a later run reads it to send
            # the same client ID (see `client_id`). It is not a secret.
            data["client"] = {"redirect_uris": [self._redirect()]}
        if self.keyring is not None:
            try:
                self.keyring.set_password(
                    KEYRING_SERVICE, self.server.name, json.dumps(saved)
                )
            except Exception as exc:  # noqa: BLE001 - too large, or locked
                self.warn(
                    f"MCP server {self.server.name}: the keyring did not take its "
                    f"tokens ({type(exc).__name__}), so they are kept in "
                    f"{self.path}, readable by you only."
                )
            else:
                data.pop("tokens", None)
                if data != before:
                    self._write_file(data)
                return
        data["tokens"] = saved
        self._write_file(data)

    def read_endpoints(self) -> OAuthMetadata | None:
        """What the sign-in service said about itself at the last sign-in."""
        saved = self._read_file().get("endpoints")
        if not isinstance(saved, dict):
            return None
        try:
            return OAuthMetadata.model_validate(saved)
        except ValueError:
            return None

    def save_endpoints(self, endpoints: OAuthMetadata | None) -> None:
        """Keep the sign-in service's addresses with the tokens. They are not
        secret, and a later run needs them to refresh the tokens."""
        if endpoints is None:
            return
        data = self._read_file()
        saved = endpoints.model_dump(mode="json", exclude_none=True)
        if data.get("endpoints") != saved:
            data["endpoints"] = saved
            self._write_file(data)

    @property
    def not_renewed(self) -> str:
        """Why these tokens were not renewed, and what to do, or "" if no
        renewal failed."""
        failed = self.failed_renewal
        return why_not_renewed(self.server, failed) if failed else ""

    def where(self) -> str:
        """Where this server's tokens are kept, for --doctor."""
        saved_in_file = isinstance(self._read_file().get("tokens"), dict)
        if self.keyring is not None and not saved_in_file:
            return f"the keyring ({keyring_name(self.keyring)})"
        return str(self.path)

    def logout(self) -> bool:
        """Forget the tokens and the registered client. True if any were kept."""
        found = False
        if self.keyring is not None:
            with contextlib.suppress(Exception):
                if self.keyring.get_password(KEYRING_SERVICE, self.server.name):
                    self.keyring.delete_password(KEYRING_SERVICE, self.server.name)
                    found = True
        with contextlib.suppress(FileNotFoundError):
            self.path.unlink()
            found = True
        return found

    def _read_file(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write_file(self, data: dict[str, Any]) -> None:
        folder = self.path.parent
        folder.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):  # Windows keeps its own permissions
            os.chmod(folder, 0o700)
        temporary = self.path.with_suffix(".tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        fd = os.open(temporary, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=1)
        with contextlib.suppress(OSError):
            os.chmod(temporary, 0o600)
        os.replace(temporary, self.path)


def is_this_machine(client_id: str) -> bool:
    """Whether a client ID is `http://127.0.0.1` with no port: the entry's way
    of saying "the address Hearth's sign-in comes back to"."""
    try:
        parts = urlsplit(client_id)
        port = parts.port
    except ValueError:
        return False
    return (
        parts.scheme == "http"
        and parts.hostname == "127.0.0.1"
        and port is None
        and parts.path in {"", "/"}
        and not parts.query
        and not parts.fragment
        and parts.username is None
    )


# -- the provider -----------------------------------------------------------------


class _Provider(OAuthClientProvider):
    """The SDK's provider, told what it does not keep between runs, and set
    right where Google's sign-in is not what it expects.

    - When the saved access token runs out. The SDK computes that only for
      tokens it receives, so a token saved by an earlier run would be sent
      after it expired, and the 401 would start a whole new sign-in instead
      of a refresh.
    - Where the sign-in service takes a refresh. The SDK learns that during a
      sign-in, and a later run that has not asked would send the refresh to
      `/token` on the MCP server's own host. That is right for few services:
      Home Assistant's is `/auth/token`, and Google's is on another host. So
      the service's addresses are saved at sign-in and given back here.
    - For a login, to sign in even where the server answered without it.
    - That a sign-in service named with and without the slash after its
      address is one service. Google's MCP servers name theirs
      `https://accounts.google.com/`, and it names itself, in its own
      description and in the `iss` its redirect carries, without the slash.
      The SDK says the two are the same server only where the MCP server
      does not describe itself, and otherwise refused the sign-in (#167).
    - The entry's `scopes`, which the SDK replaces with every scope the
      server lists: for Gmail that is all mail, sending and filters too. The
      `offline_access` the SDK adds, for a refresh token, is kept. A call
      refused for want of a scope the entry leaves out is not signed in
      again for it: a sign-in happens only at `hearth mcp login`, which
      makes no calls, and elsewhere the SDK's step-up stops at LoginNeeded.
    - Why a renewal failed. The SDK logs the status, forgets the tokens and
      goes on without a sign-in, which reads as one that was never made, and
      with a server that lists its tools to anyone, as nothing wrong at all.
    """

    store: TokenStore
    sign_in_first = False
    scopes: str | None = None

    async def async_auth_flow(
        self, request: httpx2.Request
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        """The SDK's flow, but for a login the server's first answer to a
        request with no token is taken as a 401 if it was a success.

        The SDK signs in only when a server answers 401. Google's Gmail and
        Calendar servers list their tools to anyone and refuse only a call,
        so a login that waited for a 401 signed in nothing and saved no tokens
        (#167). A server's own 401, and any error, goes to the SDK as it is.
        After a 401 made here, the SDK finds where to sign in at the server's
        well-known address. This is above the transport, so the proxies and
        certificates the client takes from the environment still apply.
        """
        flow = super().async_auth_flow(request)
        try:
            sent = await flow.__anext__()
            while True:
                response = yield sent
                if self.sign_in_first:
                    self.sign_in_first = False
                    if "authorization" not in sent.headers and response.is_success:
                        response = httpx2.Response(401, request=sent)
                if response.is_success and self._describes_the_service(sent):
                    response = await self._as_named(response)
                sent = await flow.asend(response)
        except StopAsyncIteration:
            return
        finally:
            await flow.aclose()

    def _describes_the_service(self, request: httpx2.Request) -> bool:
        """Whether this asks for the description of the sign-in service the
        MCP server named."""
        named = self.context.auth_server_url
        return named is not None and str(request.url) in (
            build_oauth_authorization_server_metadata_discovery_urls(
                named, self.context.server_url
            )
        )

    async def _as_named(self, response: httpx2.Response) -> httpx2.Response:
        """The service's description, with its `issuer` as the MCP server
        named it, where the two differ only by the slash after the address."""
        named = self.context.auth_server_url
        assert named is not None
        try:
            about = json.loads(await response.aread())
        except (ValueError, RecursionError):
            return response  # the SDK says what is wrong with it
        issuer = about.get("issuer") if isinstance(about, dict) else None
        if not isinstance(issuer, str) or issuer == named:
            return response
        if not issuers_match(issuer, named):
            return response  # another server: the SDK refuses it
        return httpx2.Response(
            response.status_code,
            json={**about, "issuer": named},
            request=response.request,
        )

    def as_its_issuer(self, result: AuthorizationCodeResult) -> AuthorizationCodeResult:
        """The redirect's `iss` as the service's description names it, where
        the two differ only by the slash after the address."""
        about = self.context.oauth_metadata
        if result.iss is None or about is None:
            return result
        issuer = str(about.issuer)
        if result.iss == issuer or not issuers_match(result.iss, issuer):
            return result
        return result.model_copy(update={"iss": issuer})

    async def _perform_authorization(self) -> httpx2.Request:
        if self.scopes:
            chosen = (self.context.client_metadata.scope or "").split()
            added = [s for s in chosen if s == "offline_access"]
            self.context.client_metadata.scope = " ".join(
                dict.fromkeys([*self.scopes.split(), *added])
            )
        return await super()._perform_authorization()

    async def _initialize(self) -> None:
        await super()._initialize()
        self.context.token_expiry_time = self.store.expires_at
        if self.context.oauth_metadata is None:
            self.context.oauth_metadata = self.store.read_endpoints()
        if self.context.is_token_valid():
            # Read again after a failed renewal: another run of Hearth has
            # renewed them since, or signed in.
            self.store.failed_renewal = None

    async def _handle_token_response(self, response: Any) -> None:
        await super()._handle_token_response(response)
        self.store.failed_renewal = None
        self.store.save_endpoints(self.context.oauth_metadata)

    async def _handle_refresh_response(self, response: httpx2.Response) -> bool:
        if await super()._handle_refresh_response(response):
            self.store.failed_renewal = None
            return True
        self.store.failed_renewal = await what_failed(response)
        # Some services take a refresh token once, and give another with the
        # new access token. If another run of Hearth was first, or signed in
        # again, this one's was refused, and what that run saved is good.
        await self._initialize()
        if self.context.is_token_valid():
            return True
        self.context.clear_tokens()
        return False


def oauth_provider(
    server: ServerConfig,
    home: Path,
    *,
    login: LoginListener | None = None,
    open_browser: Callable[[str], Any] | None = None,
    say: Callable[[str], None] = print,
    warn: Callable[[str], None] | None = None,
) -> tuple[OAuthClientProvider, TokenStore]:
    """The provider for one server. With `login`, a sign-in can happen; without
    one, a server that needs it raises LoginNeeded."""
    assert server.url is not None
    store = TokenStore(
        server,
        home,
        redirect_uri=login.redirect_uri if login else None,
        keyring=usable_keyring(),
        warn=warn,
    )
    if not login:
        saved = store._read_file().get("client")
        uris = saved.get("redirect_uris") if isinstance(saved, dict) else None
        if isinstance(uris, list) and uris:
            store.redirect_uri = str(uris[0])
    metadata = OAuthClientMetadata(
        client_name="Hearth",
        software_id="hearth-assistant",
        software_version=__version__,
        redirect_uris=[store._redirect()],  # type: ignore[list-item]
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method=(
            "client_secret_post" if server.client_secret else "none"
        ),
        scope=" ".join(server.scopes) or None,
    )

    async def show_login_page(url: str) -> None:
        if login is None:
            # Never wait on a browser from -p or serve.
            raise LoginNeeded(server.name, store.not_renewed)
        say(
            f"Sign in to {server.name} in your browser. If it does not open, "
            f"open this address:\n{url}"
        )
        with contextlib.suppress(Exception):
            (open_browser or webbrowser.open)(url)

    async def wait_for_redirect() -> AuthorizationCodeResult:
        if login is None:
            raise LoginNeeded(server.name, store.not_renewed)
        return provider.as_its_issuer(await asyncio.to_thread(login.wait))

    provider = _Provider(
        server_url=server.url,
        client_metadata=metadata,
        storage=store,
        redirect_handler=show_login_page,
        callback_handler=wait_for_redirect,
    )
    provider.store = store
    provider.sign_in_first = login is not None
    provider.scopes = " ".join(server.scopes) or None
    return provider, store


# -- the redirect -----------------------------------------------------------------


class LoginListener:
    """A one-shot listener on 127.0.0.1 at a free port, for the redirect.

    It takes the code and state, answers the browser with a page saying to go
    back to the terminal, and gives up after LOGIN_TIMEOUT seconds.
    """

    def __init__(self, timeout: float = LOGIN_TIMEOUT) -> None:
        self.timeout = timeout
        self._result: dict[str, str] = {}
        self._done = threading.Event()
        listener = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - the name http.server calls
                parts = urlsplit(self.path)
                if parts.path != CALLBACK_PATH:
                    self.send_error(404)
                    return
                query = {k: v[0] for k, v in parse_qs(parts.query).items() if v}
                ok = "code" in query
                self.send_response(200 if ok else 400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(_DONE_PAGE if ok else _FAILED_PAGE)
                if not listener._done.is_set():
                    listener._result = query
                    listener._done.set()

            def log_message(self, format: str, *args: Any) -> None:
                pass  # the URL holds the code: keep it off the terminal

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.redirect_uri = f"http://127.0.0.1:{self.port}{CALLBACK_PATH}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def wait(self) -> AuthorizationCodeResult:
        if not self._done.wait(self.timeout):
            raise TimeoutError(
                f"no sign-in came back within {self.timeout / 60:g} minutes"
            )
        result = self._result
        if "code" not in result:
            why = result.get("error_description") or result.get("error") or "no code"
            raise PermissionError(f"the sign-in was refused: {why}")
        return AuthorizationCodeResult(
            code=result["code"], state=result.get("state"), iss=result.get("iss")
        )

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
