"""Settings, read from environment variables and overridden by CLI flags."""

from __future__ import annotations

import os
import socket
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

# Best of the NPU models on hearth-bench (2026-12-05): 27 of 30 runs passed,
# against 25 for gpt-oss-20b-NPU and 18 for Qwen3-4B-Instruct-2507-NPU.
DEFAULT_MODEL = "Qwen3.5-4B-NPU"
DEFAULT_PORT = 13305
OLLAMA_PORT = 11434
# Servers Hearth can run on; with none set, it uses the first that answers.
BACKENDS = ("lemonade", "ollama")
PERMISSION_MODES = ("ask", "auto", "readonly")
# Tokens of the window kept back for the tool schemas (~1k) and estimation error.
CONTEXT_MARGIN = 2048
OFF = ("off", "0", "false", "no")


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
    # Most tokens of conversation to send, however large the model's window.
    # The NPU reads all of it again on every step at about 400 tokens a second,
    # so this is a limit on waiting: 16,000 is at most about 40 seconds.
    context_budget: int = 16000
    # Whether a model that can think before it answers is left to. The NPU
    # writes under 10 tokens a second, so thinking is a good part of a reply's
    # time. Off does not stop Qwen3.5 thinking when it has tools, as it always
    # has here: it thinks for less long.
    # On hearth-bench (2026-12-06, Qwen3.5-4B-NPU, 20 runs each way) turning
    # it off passed 20 runs against 18 and took 27.9 s a task against 34.5 s.
    thinking: bool = False
    request_timeout: float = 600.0
    debug_log: Path | None = None  # raw requests and streams, for troubleshooting
    home: Path = field(default_factory=lambda: Path.home() / ".hearth")

    @property
    def context_window(self) -> int:
        """The window Hearth asks the server for: the budget, a reply and the margin."""
        return self.context_budget + self.max_tokens + CONTEXT_MARGIN

    @property
    def memory_path(self) -> Path:
        return self.home / "memory.md"

    @property
    def history_path(self) -> Path:
        return self.home / "history"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        settings = cls()
        base_url = env.get("HEARTH_BASE_URL") or env.get("LEMONADE_BASE_URL")
        if base_url:
            settings.base_url = normalize_base_url(base_url)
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
            settings.temperature = float(temperature)
        if max_tokens := env.get("HEARTH_MAX_TOKENS"):
            settings.max_tokens = int(max_tokens)
        if context_budget := env.get("HEARTH_CONTEXT_BUDGET"):
            settings.context_budget = int(context_budget)
        if thinking := env.get("HEARTH_THINKING"):
            settings.thinking = thinking.strip().lower() not in OFF
        return settings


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


def normalize_base_url(url: str) -> str:
    """Accept `host:port`, `http://host:port` or a URL that already ends in /v1."""
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = f"http://{url}"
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


def is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False
