"""The MCP servers the user lists in ~/.hearth/mcp.json (#159).

The file has the `mcpServers` shape other clients use, so an entry can be
copied from a server's README. Reading it needs no extra packages: only
running the servers needs the `mcp` extra.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import decode_text

# Keys an entry may have: the server's own, then Hearth's.
_STDIO_KEYS = {"command", "args", "env", "cwd"}
_HTTP_KEYS = {"url", "headers"}
_HEARTH_KEYS = {
    "type", "tools", "read_only", "always_ask", "drafts", "from_others",
    "instructions", "enabled", "auth", "client_id", "client_secret", "scopes",
    "timeout", "start_timeout",
}  # fmt: skip
# Those a ${VAR} is put in for.
_EXPANDED = (*_STDIO_KEYS, *_HTTP_KEYS, "client_id", "client_secret")
# `type` is written by some clients ("stdio", "http", "streamable-http"). The
# old HTTP+SSE transport, deprecated since protocol version 2025-03-26, is not
# offered. Not a set, which cannot look up a list or an object given as `type`.
_TYPES = ("stdio", "http", "streamable-http", "streamableHttp")
# A server's name starts every tool name it offers, which OpenAI-style
# function names limit to these characters.
_SERVER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")
_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
# Seconds to start a server, and for a call to answer.
START_TIMEOUT = 30.0
CALL_TIMEOUT = 120.0


class ConfigError(ValueError):
    """An entry that cannot be used. The message names the server and the key."""


@dataclass
class ServerConfig:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    # Only these tools are offered to the model; None offers all.
    tools: list[str] | None = None
    # Tools that run without asking.
    read_only: frozenset[str] = frozenset()
    # Tools that ask even in auto mode, and that "always" does not cover.
    always_ask: frozenset[str] = frozenset()
    # For some of those, the calls that need not: by tool, the values an
    # argument may have, as {tool: {argument: values}}. See `McpTool.spared`.
    ask_unless: dict[str, dict[str, frozenset[str]]] = field(default_factory=dict)
    # Tools that write a draft and send nothing: once text someone else wrote
    # is in the conversation, they still ask only as other tools do (#339).
    drafts: frozenset[str] = frozenset()
    # Tools whose results hold text someone else wrote, such as an email:
    # the agent marks each as not the user's instructions (#258).
    from_others: frozenset[str] = frozenset()
    # The user's own words on using the server, put in the system prompt
    # while its tools are offered (#302).
    instructions: str = ""
    enabled: bool = True
    # "oauth" to sign in with `hearth mcp login NAME`.
    auth: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    # The environment variables those two are read from, by name, to say which
    # to check when the sign-in service refuses them.
    client_variables: list[str] = field(default_factory=list)
    scopes: list[str] = field(default_factory=list)
    timeout: float = CALL_TIMEOUT
    start_timeout: float = START_TIMEOUT
    # The entry as the file has it, with each ${VAR} left in. What is shown
    # comes from here: the values above can hold a token.
    entry: dict[str, Any] = field(default_factory=dict, repr=False)
    # What was put in for each ${VAR}, by name: to keep out of errors and the log.
    variables: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def transport(self) -> str:
        return "stdio" if self.command else "http"

    def has_variable(self, key: str) -> bool:
        """Whether its `command`, `cwd` or `url` has a ${VAR} in the file: what
        was put in for it can be a token."""
        return bool(_VARIABLE.search(self.entry.get(key, "")))

    def where(self) -> str:
        """Where the server runs, for /mcp: its url or command as the file has
        it. Never a header's value, nor a variable's."""
        if "url" in self.entry:
            return str(self.entry["url"])
        return " ".join([str(self.entry.get("command")), *self.entry.get("args", [])])


@dataclass
class McpConfig:
    servers: list[ServerConfig] = field(default_factory=list)
    # One line per entry that could not be used; Hearth starts without it.
    errors: list[str] = field(default_factory=list)
    path: Path | None = None

    @property
    def enabled(self) -> list[ServerConfig]:
        return [server for server in self.servers if server.enabled]

    def server(self, name: str) -> ServerConfig | None:
        return next((s for s in self.servers if s.name == name), None)


def config_path(home: Path) -> Path:
    return home / "mcp.json"


def load_config(path: Path, env: Mapping[str, str] | None = None) -> McpConfig:
    """Read the file. A missing file is no servers; a broken one is an error."""
    env = os.environ if env is None else env
    config = McpConfig(path=path)
    try:
        text = decode_text(path.read_bytes())
    except FileNotFoundError:
        return config
    except OSError as exc:
        config.errors.append(f"{path}: cannot read it: {exc.strerror or exc}")
        return config
    except UnicodeDecodeError:
        # Such as the Windows code page, which PowerShell's plain Set-Content
        # writes: it ended Hearth with a traceback (#394).
        config.errors.append(
            f"{path}: not saved as UTF-8; open it in an editor and save it as UTF-8"
        )
        return config
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        config.errors.append(
            f"{path}: not valid JSON (line {exc.lineno}, column {exc.colno}): {exc.msg}"
        )
        return config
    except ValueError:  # all else it refuses: Python limits a number's digits
        config.errors.append(f"{path}: a number in it has too many digits")
        return config
    except RecursionError:
        config.errors.append(f"{path}: the lists or objects in it are nested too deep")
        return config
    servers = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        config.errors.append(f'{path}: give the servers as {{"mcpServers": {{...}}}}')
        return config
    for name, entry in servers.items():
        try:
            config.servers.append(parse_server(str(name), entry, env))
        except ConfigError as exc:
            config.errors.append(f"MCP server {name!r}: {exc}")
    return config


def parse_server(name: str, entry: Any, env: Mapping[str, str]) -> ServerConfig:
    if not _SERVER_NAME.fullmatch(name):
        raise ConfigError(
            "a name is up to 32 letters, digits, - and _, starting with a "
            "letter or digit, as it starts the name of each of its tools"
        )
    if not isinstance(entry, dict):
        raise ConfigError("give the server as an object")
    unknown = set(entry) - _STDIO_KEYS - _HTTP_KEYS - _HEARTH_KEYS
    if unknown:
        raise ConfigError(f"unknown key {sorted(unknown)[0]!r}")
    server = ServerConfig(name=name, entry=entry)
    server.enabled = _bool(entry, "enabled", True)
    kind = entry.get("type")
    if kind is not None and kind not in _TYPES:
        raise ConfigError(
            f"type {kind!r} is not supported; use stdio or http (the old "
            "HTTP+SSE transport is not offered)"
        )
    has_command, has_url = "command" in entry, "url" in entry
    if has_command == has_url:
        raise ConfigError("give either command (a program to run) or url")
    if has_command:
        if extra := set(entry) & _HTTP_KEYS:
            raise ConfigError(f"{sorted(extra)[0]} is for a server with a url")
        server.command = _not_empty(entry, "command", env)
        server.args = [_expand(a, "args", env) for a in _strings(entry, "args")]
        server.env = {
            k: _expand(v, f"env.{k}", env) for k, v in _string_map(entry, "env").items()
        }
        if "cwd" in entry:
            folder = Path(_not_empty(entry, "cwd", env))
            try:
                server.cwd = str(folder.expanduser())
            except (RuntimeError, ValueError):  # such as ~name, with no such user
                raise ConfigError("cwd: there is no home folder for its ~") from None
    else:
        if extra := set(entry) & (_STDIO_KEYS - {"command"}):
            raise ConfigError(f"{sorted(extra)[0]} is for a server with a command")
        server.url = _expand(_str(entry, "url"), "url", env)
        if not re.match(r"https?://", server.url):
            raise ConfigError("url must start with http:// or https://")
        server.headers = {
            k: _header(_expand(v, f"headers.{k}", env), k)
            for k, v in _string_map(entry, "headers").items()
        }
    if "tools" in entry:
        server.tools = _strings(entry, "tools")
    server.read_only = frozenset(_strings(entry, "read_only"))
    server.always_ask, server.ask_unless = _always_ask(entry)
    server.drafts = frozenset(_strings(entry, "drafts"))
    server.from_others = frozenset(_strings(entry, "from_others"))
    if "instructions" in entry:
        server.instructions = _str(entry, "instructions").strip()
    for first, second in (
        ("read_only", "always_ask"),
        ("read_only", "drafts"),
        ("always_ask", "drafts"),
    ):
        if both := getattr(server, first) & getattr(server, second):
            raise ConfigError(f"{sorted(both)[0]!r} is in both {first} and {second}")
    auth = entry.get("auth")
    if auth is not None:
        if auth != "oauth":
            raise ConfigError('auth can only be "oauth"')
        if server.url is None:
            raise ConfigError("auth is for a server with a url")
        server.auth = auth
    for key in ("client_id", "client_secret"):
        if key in entry:
            if server.auth is None:
                raise ConfigError(f'{key} needs "auth": "oauth"')
            given = _str(entry, key)
            setattr(server, key, _expand(given, key, env))
            server.client_variables += [
                name
                for name in dict.fromkeys(_VARIABLE.findall(given))
                if name not in server.client_variables
            ]
    if "scopes" in entry:
        if server.auth is None:
            raise ConfigError('scopes needs "auth": "oauth"')
        server.scopes = _strings(entry, "scopes")
    if "timeout" in entry:
        server.timeout = _seconds(entry, "timeout")
    if "start_timeout" in entry:
        server.start_timeout = _seconds(entry, "start_timeout")
    expanded = str([entry[key] for key in _EXPANDED if key in entry])
    # Not every name is set: nothing is put in for one in a header's own name.
    names = _VARIABLE.findall(expanded)
    server.variables = {name: env[name] for name in names if name in env}
    return server


def _seconds(entry: dict[str, Any], key: str) -> float:
    value = entry[key]
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ConfigError(f"{key} is a number of seconds")
    if not value > 0:  # NaN too, which JSON does not have and Python reads
        raise ConfigError(f"{key} must be above 0")
    try:
        return float(value)
    except OverflowError:
        raise ConfigError(f"{key} is too large a number") from None


def _expand(value: str, key: str, env: Mapping[str, str]) -> str:
    """Put in each ${VAR}. An unset variable is an error that names it, never
    its value, so no token reaches a message or the debug log."""

    def value_of(match: re.Match[str]) -> str:
        name = match[1]
        if name not in env:
            raise ConfigError(f"{key}: the environment variable {name} is not set")
        return env[name]

    return _VARIABLE.sub(value_of, value)


def _not_empty(entry: dict[str, Any], key: str, env: Mapping[str, str]) -> str:
    """The value with each ${VAR} put in, if that leaves any: an empty `cwd`
    would be the folder Hearth was started in, which can be a project's."""
    value = _expand(_str(entry, key), key, env)
    if not value:
        raise ConfigError(f"{key}: the environment variable in it is empty")
    return value


def _header(value: str, name: str) -> str:
    """The value as a header can hold it: a variable set from a file often ends
    in a line break. The error does not quote it, as it can be a token."""
    value = value.strip()
    if re.search(r"[\0-\x08\n-\x1f\x7f]", value):
        raise ConfigError(
            f"headers.{name}: there is a line break or another control character "
            "in it, which no header can hold"
        )
    return value


def _str(entry: dict[str, Any], key: str) -> str:
    value = entry[key]
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{key} must be a string")
    return value


def _bool(entry: dict[str, Any], key: str, default: bool) -> bool:
    value = entry.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"{key} must be true or false")
    return value


def _strings(entry: dict[str, Any], key: str) -> list[str]:
    value = entry.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{key} must be a list of strings")
    return list(value)


def _always_ask(
    entry: dict[str, Any],
) -> tuple[frozenset[str], dict[str, dict[str, frozenset[str]]]]:
    """The tools of `always_ask`, and what `unless` says for those given as
    {"tool": name, "unless": {argument: [values]}}."""
    value = entry.get("always_ask", [])
    wrong = ConfigError(
        "always_ask must be a list of tool names, or of "
        '{"tool": name, "unless": {argument: [values]}}'
    )
    if not isinstance(value, list):
        raise wrong
    names: list[str] = []
    unless: dict[str, dict[str, frozenset[str]]] = {}
    for item in value:
        if isinstance(item, str):
            names.append(item)
            continue
        if not isinstance(item, dict) or set(item) != {"tool", "unless"}:
            raise wrong
        tool, rule = item["tool"], item["unless"]
        if not isinstance(tool, str) or not tool:
            raise wrong
        if (
            not isinstance(rule, dict)
            or not rule
            or not all(
                isinstance(values, list)
                and values
                and all(isinstance(v, str) for v in values)
                for values in rule.values()
            )
        ):
            raise ConfigError(
                f"unless for {tool!r} must give the values an argument may "
                "have, as {argument: [values]}"
            )
        if tool in unless:
            raise ConfigError(f"{tool!r} is in always_ask twice")
        unless[tool] = {str(k): frozenset(v) for k, v in rule.items()}
        names.append(tool)
    if twice := sorted(t for t in unless if names.count(t) > 1):
        raise ConfigError(f"{twice[0]!r} is in always_ask twice")
    return frozenset(names), unless


def _string_map(entry: dict[str, Any], key: str) -> dict[str, str]:
    value = entry.get(key, {})
    if not isinstance(value, dict) or not all(
        isinstance(v, str) for v in value.values()
    ):
        raise ConfigError(f"{key} must be an object of strings")
    return {str(k): v for k, v in value.items()}


INSTALL_HINT = (
    "Tools from MCP servers need the mcp extra: run `uv sync --extra mcp` in "
    "Hearth's folder"
)


def extra_installed() -> bool:
    """Whether the `mcp` extra is installed: the SDK, and keyring with it."""
    import importlib.util

    return all(importlib.util.find_spec(name) for name in ("mcp", "keyring"))
