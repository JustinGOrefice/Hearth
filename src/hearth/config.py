"""Settings, read from environment variables and overridden by CLI flags."""

from __future__ import annotations

import codecs
import math
import os
import re
import socket
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

# Best of the NPU models on hearth-bench (2026-12-05): 27 of 30 runs passed,
# against 25 for gpt-oss-20b-NPU and 18 for Qwen3-4B-Instruct-2507-NPU.
DEFAULT_MODEL = "Qwen3.5-4B-NPU"
DEFAULT_PORT = 13305
OLLAMA_PORT = 11434
MAX_PORT = 65535
# Servers Hearth can run on; with none set, it uses the first that answers.
BACKENDS = ("lemonade", "ollama")
PERMISSION_MODES = ("ask", "auto", "readonly")
# The longest request timeout, in seconds: a day. Windows takes no wait of 25
# days or more, and every request would fail.
MAX_REQUEST_TIMEOUT = 86_400
# Tokens of the window kept back for estimation error. The tool schemas are
# measured and kept back on their own (Settings.schema_tokens, #159): Hearth's
# own take about 1,600, and each MCP server adds its tools'.
CONTEXT_MARGIN = 768
OFF = ("off", "0", "false", "no")
ON = ("on", "1", "true", "yes")


@dataclass
class Settings:
    """Everything the assistant can be configured with."""

    base_url: str | None = None  # None: probe localhost, then the Windows host
    backend: str | None = None  # lemonade, ollama, or None for whichever answers
    model: str = DEFAULT_MODEL
    max_tokens: int = 2048
    # 0 is the most reliable for tool calls: measured on Qwen3-4B-Instruct-2507-NPU,
    # 9 of 9 requests made a real tool call at 0.0 but only 6 of 9 at 0.3 and 0.7.
    temperature: float = 0.0
    permission_mode: str = "ask"
    max_steps: int = 25
    tool_output_chars: int = 6000
    # Whether a file's older pages are replaced by a note as the model reads
    # on in it (#58). It keeps Qwen3.5 on the NPU to the request, and it took
    # from bonsai-2:27b on a GPU the pages it was reading a long file for
    # (#203), so the server found decides: connect() turns it off on Ollama.
    replace_older_pages: bool = True
    # Most tokens of conversation to send, however large the model's window.
    # The NPU reads all of it again on every step at about 400 tokens a second,
    # so this is a limit on waiting: 16,000 is at most about 40 seconds.
    context_budget: int = 16000
    # Whether HEARTH_CONTEXT_BUDGET or an option chose the budget. If not, the
    # server's own default replaces it once Hearth connects (32,000 on Ollama).
    context_budget_set: bool = False
    # Whether a model that can think before it answers is left to. The NPU
    # writes under 10 tokens a second, so thinking is a good part of a reply's
    # time. Off does not stop Qwen3.5-4B-NPU thinking, and two measurements
    # of turning it off differ. In #42 (2026-12-06, 20 runs each way) off
    # passed 20 runs against 18 and took 27.9 s a task against 34.5 s. In
    # #263, over 111 runs each way, it made no difference: a median of 88
    # tokens a reply off against 91 on, and 85 passed both ways. On
    # Lemonade's llama.cpp backend, the GGUF models', off means no thinking.
    thinking: bool = False
    # How long Ollama keeps the model loaded after a request (#110): a
    # duration such as "30m", seconds as a number, -1 for as long as Ollama
    # runs, or None for Ollama's own 5 minutes. After those 5 minutes the next
    # message waited 7.7 s, 6.6 s of it loading gpt-oss:20b again (RTX 4080
    # SUPER), but a loaded model holds 11.9 GiB of video memory that games
    # and other programs cannot use. 30 minutes is a guess between the two.
    keep_alive: str | int | None = "30m"
    # Seconds a request waits while the server sends nothing. Ollama sends
    # nothing of a tool call until it is whole, so on a slow card a long call
    # can take longer than this (#402).
    request_timeout: float = 600.0
    debug_log: Path | None = None  # raw requests and streams, for troubleshooting
    # Whether interactive conversations are saved, for `hearth --continue`.
    save_sessions: bool = True
    # A SearXNG instance for web_search (#163). None: the tool is not offered.
    search_url: str | None = None
    # Whether replies are read aloud (#168), so the prompt asks for spoken
    # ones. The chat turns it on with --voice or /voice, once voice starts.
    voice: bool = False
    # Whether replies swear, joke and roast the user. HEARTH_COMBAT, --combat
    # and /combat turn it on; what the tools write is asked to stay clean.
    combat: bool = False
    home: Path = field(default_factory=lambda: Path.home() / ".hearth")
    # Estimated tokens of every tool schema sent with each request: None for
    # Hearth's own tools only. Set when MCP servers add theirs. See
    # agent.tool_tokens and agent.context_window.
    schema_tokens: int | None = None
    # The MCP servers as the doctor found them (a cli.FoundServers, or None),
    # for what a prompt limit leaves beside them.
    mcp_found: Any = None

    @property
    def mcp_config_path(self) -> Path:
        return self.home / "mcp.json"

    @property
    def memory_path(self) -> Path:
        return self.home / "memory.md"

    @property
    def reminders_path(self) -> Path:
        return self.home / "reminders.json"

    @property
    def history_path(self) -> Path:
        return self.home / "history"

    @property
    def sessions_path(self) -> Path:
        return self.home / "sessions"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        settings = cls()
        for name in ("HEARTH_BASE_URL", "LEMONADE_BASE_URL"):
            if base_url := env.get(name):
                settings.base_url = normalize_base_url(base_url, name)
                break
        if backend := env.get("HEARTH_BACKEND"):
            settings.backend = validate_backend(backend)
        if model := env.get("HEARTH_MODEL"):
            settings.model = model
        if mode := env.get("HEARTH_PERMISSION_MODE"):
            settings.permission_mode = validate_mode(mode)
        if home := env.get("HEARTH_HOME"):
            settings.home = Path(home).expanduser()
        if debug_log := env.get("HEARTH_DEBUG_LOG"):
            settings.debug_log = Path(debug_log).expanduser()
        if temperature := env.get("HEARTH_TEMPERATURE"):
            settings.temperature = parse_temperature(temperature)
        if max_tokens := env.get("HEARTH_MAX_TOKENS"):
            settings.max_tokens = parse_tokens("HEARTH_MAX_TOKENS", max_tokens)
        if output := env.get("HEARTH_TOOL_OUTPUT_CHARS"):
            settings.tool_output_chars = parse_count("HEARTH_TOOL_OUTPUT_CHARS", output)
        if context_budget := env.get("HEARTH_CONTEXT_BUDGET"):
            settings.context_budget = parse_tokens(
                "HEARTH_CONTEXT_BUDGET", context_budget
            )
            settings.context_budget_set = True
        if thinking := env.get("HEARTH_THINKING"):
            settings.thinking = parse_switch("HEARTH_THINKING", thinking)
        if save := env.get("HEARTH_SAVE_SESSIONS"):
            settings.save_sessions = parse_switch("HEARTH_SAVE_SESSIONS", save)
        if combat := env.get("HEARTH_COMBAT"):
            # Only for a word that means on: a mistake should not swear at anyone.
            settings.combat = combat.strip().lower() in ON
        if search_url := env.get("HEARTH_SEARCH_URL", "").strip():
            settings.search_url = parse_search_url(search_url)
        if keep_alive := env.get("HEARTH_KEEP_ALIVE"):
            settings.keep_alive = parse_keep_alive(keep_alive)
        if timeout := env.get("HEARTH_REQUEST_TIMEOUT"):
            settings.request_timeout = parse_request_timeout(timeout)
        return settings


def parse_switch(name: str, value: str) -> bool:
    """A setting that is on or off, refused at start-up for any other word (#512)."""
    word = value.strip().lower()
    if word in ON:
        return True
    if word in OFF:
        return False
    raise ValueError(
        f"{name}={value!r}: give on or off (also 1/0, true/false or yes/no)"
    )


def parse_temperature(value: str) -> float:
    """HEARTH_TEMPERATURE: a number from 0 up."""
    try:
        temperature = float(value)
    except ValueError:
        temperature = math.nan
    if not (math.isfinite(temperature) and temperature >= 0):
        raise ValueError(
            f"HEARTH_TEMPERATURE={value!r}: give a number from 0 up, such as 0 or 0.7"
        )
    return temperature


def parse_count(name: str, value: str) -> int:
    """A count of characters from the setting `name`: a whole number above 0."""
    try:
        count = int(value)
    except ValueError:
        count = 0
    if count <= 0:
        raise ValueError(
            f"{name}={value!r}: give a whole number of characters above 0, such as 6000"
        )
    return count


def parse_tokens(name: str, value: str) -> int:
    """A count of tokens from the setting `name`: a whole number above 0."""
    try:
        tokens = int(value)
    except ValueError:
        tokens = 0
    if tokens <= 0:
        raise ValueError(
            f"{name}={value!r}: give a whole number of tokens above 0, such as 4096"
        )
    return tokens


def parse_request_timeout(value: str) -> float:
    """HEARTH_REQUEST_TIMEOUT: a number of seconds above 0."""
    try:
        seconds = float(value)
    except ValueError:
        seconds = 0.0
    if not 0 < seconds <= MAX_REQUEST_TIMEOUT:  # refuses nan too
        raise ValueError(
            f"HEARTH_REQUEST_TIMEOUT={value!r}: give a number of seconds above 0, "
            f"up to {MAX_REQUEST_TIMEOUT}, such as 1800"
        )
    return seconds


# A duration as Ollama (Go) reads it: "30m", "1h30m", "90s".
_DURATION = re.compile(r"-?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:ns|us|µs|ms|s|m|h))+")


def parse_keep_alive(value: str) -> str | int | None:
    """HEARTH_KEEP_ALIVE as Ollama takes it.

    A bare number goes as a number of seconds: Ollama reads "-1" as a string
    as a duration with no unit and refuses it. "default" leaves it to Ollama.
    """
    value = value.strip().lower()
    if value == "default":
        return None
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if _DURATION.fullmatch(value):
        return value
    raise ValueError(
        f"HEARTH_KEEP_ALIVE={value!r}: give a duration such as 30m or 2h, a number "
        "of seconds, -1 to keep the model loaded while Ollama runs, or default "
        "for Ollama's own 5 minutes"
    )


def normalize_search_url(url: str) -> str:
    """HEARTH_SEARCH_URL: `host:port`, a URL, or one that ends in /search."""
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = f"http://{url}"
    return url.removesuffix("/search")


def check_url(name: str, value: str, url: str, give: str) -> None:
    """Refuse a url, made from the value of the setting `name`, that no request
    can go to, so a typo is seen at start-up and not as every request failing."""
    reason = "it needs an http or https URL with a host"
    try:
        parsed = httpx.URL(url)
        if parsed.port is not None and parsed.port > MAX_PORT:
            reason = f"Invalid port: {parsed.port} is above {MAX_PORT}"
        elif parsed.scheme in ("http", "https") and parsed.host:
            return
    except httpx.InvalidURL as exc:
        reason = str(exc)
    raise ValueError(f"{name}={value!r}: {reason}. Give {give}")


def parse_search_url(value: str) -> str:
    """HEARTH_SEARCH_URL, refused at start-up when it cannot be a URL."""
    give = "your SearXNG's address, such as localhost:8888"
    check_url("HEARTH_SEARCH_URL", value, normalize_search_url(value), give)
    return value.strip()


def validate_mode(mode: str) -> str:
    if mode not in PERMISSION_MODES:
        raise ValueError(
            f"Unknown permission mode {mode!r}; use one of {', '.join(PERMISSION_MODES)}"
        )
    return mode


def validate_backend(backend: str) -> str:
    backend = backend.strip().lower()
    if backend not in BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; use one of {', '.join(BACKENDS)}"
        )
    return backend


def normalize_base_url(value: str, name: str = "--base-url") -> str:
    """Accept `host:port`, `http://host:port` or a URL that already ends in /v1.

    Anything else is a ValueError that names the setting it came from."""
    url = value.strip().rstrip("/")
    if "://" not in url:
        url = f"http://{url}"
    check_url(name, value, url, "the server's address, such as localhost:13305")
    if url.endswith("/api/v1") or url.endswith("/v1"):
        return url
    return f"{url}/v1"


def windows_host_ip(route_file: Path = Path("/proc/net/route")) -> str | None:
    """The default gateway, which under WSL2 NAT networking is the Windows host."""
    try:
        lines = route_file.read_text().splitlines()[1:]
    except OSError:
        return None
    for line in lines:
        fields = line.split()
        if len(fields) > 2 and fields[1] == "00000000":
            return socket.inet_ntoa(struct.pack("<L", int(fields[2], 16)))
    return None


def candidate_base_urls(port: int = DEFAULT_PORT) -> list[str]:
    urls = [f"http://localhost:{port}/v1"]
    if host := windows_host_ip():
        urls.append(f"http://{host}:{port}/v1")
    return urls


def text_encoding(data: bytes) -> tuple[bytes, str]:
    """The byte order mark that data starts with, if any, and the encoding of
    what follows it: UTF-8 where there is none."""
    for mark, encoding in (
        (codecs.BOM_UTF8, "utf-8"),
        (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
    ):
        if data.startswith(mark):
            return mark, encoding
    return b"", "utf-8"


def decode_text(data: bytes, errors: str = "strict") -> str:
    """The text of a file or of piped input that something else wrote: UTF-8,
    with or without its byte order mark, or UTF-16 when the bytes start with
    that mark, as a file written by Windows PowerShell does (#394).

    No other encoding is guessed at. With errors="strict" it is a
    UnicodeDecodeError, for the caller to say which file it was.
    """
    mark, encoding = text_encoding(data)
    text = data[len(mark) :].decode(encoding, errors=errors)
    # UTF-32, and UTF-16 without the mark, are read without an error, as text
    # with a NUL beside each letter: mcp.json was then called invalid JSON
    # (#417). NULs alone are no encoding's text: a crash of the computer can
    # leave a file so.
    if errors == "strict" and {"\0"} < set(text[:4]):
        reason = "a NUL beside a letter, as in UTF-32 or in UTF-16 without its mark"
        raise UnicodeDecodeError(encoding, data, 0, len(data), reason)
    return text


def encode_text(text: str) -> bytes:
    """The text as UTF-8, with U+FFFD for each character UTF-8 has no bytes for.

    Those are the surrogates, one half of a pair each. Python puts one in a
    file's name for each byte that is not UTF-8, and JSON can hold half an
    emoji (#395). A pair whose halves come as two characters is the one
    character it stands for.
    """
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        pairs = text.encode("utf-16-le", errors="surrogatepass")
        return pairs.decode("utf-16-le", errors="replace").encode("utf-8")


_CONTROLS = re.compile(r"[\x00-\x1f\x7f-\x9f\ufffe\uffff]")


def without_controls(text: str) -> str:
    """A reminder's text on one line, with no control characters. A NUL fits in no
    command line, and ended the watcher (#500). A Windows toast fails for most of
    those below U+0020, and for U+FFFE and U+FFFF."""
    return " ".join(_CONTROLS.sub(" ", text).split())


def is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False
