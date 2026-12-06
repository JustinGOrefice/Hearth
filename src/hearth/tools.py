"""Tools the assistant can call, in OpenAI function-calling format.

Descriptions are kept short on purpose: every schema is sent with every request,
and on the NPU each prompt token costs prefill time.
"""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
import shlex
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, ClassVar, Literal

import httpx

Kind = Literal["read", "write", "exec", "network", "memory"]

SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", "htmlcov",
}  # fmt: skip

# Never run these, whatever the permission mode.
BLOCKED_COMMANDS = [
    # rm of /, ~ or $HOME, with any options (-rf, --recursive, --no-preserve-root).
    re.compile(
        r"\brm\s+(-[\w-]*\s+)*[\"']?(/|~/?|\$HOME/?|\$\{HOME\}/?)[\"']?(\s|$|\*)"
    ),
    re.compile(r"\bmkfs(\.\w+)?\b"),
    re.compile(r"\bdd\b.*\bof=/dev/"),
    re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
    re.compile(r">\s*/dev/sd[a-z]"),
]

# Programs that only read. `env` is left out on purpose: it runs its arguments.
READ_ONLY_COMMANDS = {
    "ls", "cat", "head", "tail", "wc", "pwd", "which", "whoami", "date", "echo",
    "grep", "rg", "file", "stat", "du", "df", "tree", "uname", "printenv",
    "ps", "free", "uptime", "nproc", "id", "basename", "dirname", "realpath",
}  # fmt: skip
# Options that make an otherwise read-only program write files or run commands.
UNSAFE_OPTIONS = {
    "date": ("-s", "--set"),
    "file": ("-C", "--compile"),
    "rg": ("--pre",),
    "tree": ("-o",),
    "find": ("-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fls"),
    "git": ("--output",),
}
READ_ONLY_GIT = {"status", "log", "diff", "show", "blame", "rev-parse"}
# These git subcommands only read when given no arguments other than these.
READ_ONLY_GIT_LISTING = {
    "branch": {"-a", "-r", "-v", "-vv", "--all", "--remotes", "--verbose",
               "--show-current", "--list"},
    "remote": {"-v", "--verbose"},
}  # fmt: skip
# Anything that can redirect output, run a nested command or start a background
# job makes a command not read-only, whatever its program.
_UNSAFE_SHELL = re.compile(r"[>`\n\r]|<\(|\$\(|(?<!&)&(?!&)|\b(tee|xargs|sudo)\b")
_CWD_MARKER = "__HEARTH_CWD__"


class ToolError(Exception):
    """A tool failed in a way the model should hear about and can recover from."""


@dataclass
class ToolContext:
    cwd: Path
    memory_path: Path
    output_limit: int = 6000
    todos: list[dict[str, str]] = field(default_factory=list)
    http_transport: httpx.BaseTransport | None = None

    def resolve(self, path: str) -> Path:
        candidate = Path(os.path.expanduser(path))
        if not candidate.is_absolute():
            candidate = self.cwd / candidate
        return candidate.resolve()

    def missing(self, what: str, path: Path) -> ToolError:
        """The error for a path that does not exist.

        Small models often make up an absolute path from the working directory
        (dropping a folder, or inventing one), so a missing path outside it
        gets a pointer back, and to a file of the same name if there is one.
        """
        message = f"no such {what}: {path}"
        if not path.is_relative_to(self.cwd):
            message += (
                f". The working directory is {self.cwd}; give paths relative to it"
            )
            if (self.cwd / path.name).exists():
                message += f", such as {path.name}"
        return ToolError(message)


class Tool(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    parameters: ClassVar[dict[str, Any]]
    default_kind: ClassVar[Kind] = "read"

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def kind(self, args: dict[str, Any]) -> Kind:
        return self.default_kind

    def summary(self, args: dict[str, Any]) -> str:
        """One line for the terminal: what this call is about to do."""
        first = next(iter(self.parameters.get("required", [])), None)
        return str(args.get(first, "")) if first else ""

    def blocked_reason(self, args: dict[str, Any]) -> str | None:
        return None

    def check_args(self, args: dict[str, Any]) -> None:
        missing = [k for k in self.parameters.get("required", []) if k not in args]
        if missing:
            raise ToolError(f"missing required argument(s): {', '.join(missing)}")

    @abstractmethod
    def run(self, args: dict[str, Any], ctx: ToolContext) -> str: ...


# The tool a made-up name most likely meant, by its first word: Qwen3.5 asks
# for read_function, read_project and read_def when it wants read_file.
_TOOL_BY_VERB = {
    **dict.fromkeys(["read", "view", "open", "cat", "show"], "read_file"),
    **dict.fromkeys(["list", "find", "ls", "glob"], "glob"),
    **dict.fromkeys(["search", "grep", "rg"], "grep"),
    **dict.fromkeys(
        [
            "run",
            "exec",
            "execute",
            "shell",
            "terminal",
            "command",
            "python",
            "python3",
            "sh",
            "node",
        ],
        "bash",
    ),  # fmt: skip
    **dict.fromkeys(["write", "create", "save"], "write_file"),
    **dict.fromkeys(["edit", "replace", "modify", "patch"], "edit_file"),
    **dict.fromkeys(["fetch", "browse", "http", "download"], "web_fetch"),
}


def suggest_tool(name: str, available: Iterable[str]) -> str | None:
    """The tool a call to an unknown tool most likely meant, if any."""
    available = list(available)
    verb = re.split(r"[_\W]", name.lower(), maxsplit=1)[0]
    if (guess := _TOOL_BY_VERB.get(verb)) in available:
        return guess
    close = difflib.get_close_matches(name.lower(), available, n=1, cutoff=0.6)
    return close[0] if close else None


def _obj(required: list[str], **props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required}


def _str(description: str) -> dict[str, Any]:
    return {"type": "string", "description": description}


def _int(description: str) -> dict[str, Any]:
    return {"type": "integer", "description": description}


def truncate(text: str, limit: int) -> str:
    """Keep the head and tail of long output, where the useful parts usually are."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [{omitted} characters omitted] ...\n{text[-tail:]}"


# ---------------------------------------------------------------------------
# Shell
# ---------------------------------------------------------------------------


class BashTool(Tool):
    name = "bash"
    description = (
        "Run a bash command and return its output. The working directory "
        "persists between calls, so `cd` works."
    )
    parameters = _obj(
        ["command"],
        command=_str("The command to run"),
        timeout=_int("Seconds before the command is stopped (default 120)"),
    )
    default_kind = "exec"

    def kind(self, args: dict[str, Any]) -> Kind:
        return "read" if is_read_only_command(str(args.get("command", ""))) else "exec"

    def blocked_reason(self, args: dict[str, Any]) -> str | None:
        command = str(args.get("command", ""))
        if any(p.search(command) for p in BLOCKED_COMMANDS):
            return "this command could destroy the system and is never run"
        return None

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        command = str(args["command"])
        timeout = int(args.get("timeout") or 120)
        script = (
            f"{command}\n__gf_status=$?\n"
            f"printf '\\n{_CWD_MARKER}%s' \"$PWD\"\nexit $__gf_status"
        )
        try:
            proc = subprocess.run(
                ["bash", "-c", script],
                cwd=ctx.cwd,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as exc:
            raise ToolError(f"command timed out after {timeout}s") from exc

        stdout, _, new_cwd = proc.stdout.rpartition(_CWD_MARKER)
        if not _:
            stdout, new_cwd = proc.stdout, ""
        if new_cwd and Path(new_cwd).is_dir():
            ctx.cwd = Path(new_cwd)

        parts = [stdout.rstrip("\n")]
        if proc.stderr.strip():
            parts.append(f"[stderr]\n{proc.stderr.rstrip()}")
        if proc.returncode != 0:
            parts.append(f"[exit code {proc.returncode}]")
        output = "\n".join(p for p in parts if p) or "(no output)"
        return truncate(output, ctx.output_limit)


def is_read_only_command(command: str) -> bool:
    """Conservative: true only for simple commands that cannot change anything."""
    if not command.strip() or _UNSAFE_SHELL.search(command):
        return False
    for segment in re.split(r"&&|\|\||;|\|", command):
        try:
            words = shlex.split(segment)
        except ValueError:
            return False
        if words and not _is_read_only_program(words):
            return False
    return True


def _is_read_only_program(words: list[str]) -> bool:
    program, args = words[0], words[1:]
    unsafe = UNSAFE_OPTIONS.get(program, ())
    if any(a == u or a.startswith(u) for a in args for u in unsafe):
        return False
    if program == "git":
        if not args:
            return False
        if args[0] in READ_ONLY_GIT:
            return True
        allowed = READ_ONLY_GIT_LISTING.get(args[0])
        return allowed is not None and all(a in allowed for a in args[1:])
    return program == "find" or program in READ_ONLY_COMMANDS


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "Read a text file. Lines are numbered. Use offset/limit for big files."
    )
    parameters = _obj(
        ["path"],
        path=_str("File path"),
        offset=_int("First line to read, from 1 (default 1)"),
        limit=_int("Most lines to read (default 400)"),
    )
    max_bytes = 5 * 1024 * 1024

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        path = ctx.resolve(str(args["path"]))
        if not path.is_file():
            raise ctx.missing("file", path)
        if path.stat().st_size > self.max_bytes:
            raise ToolError(f"{path} is larger than 5 MB; use bash with head or grep")
        raw = path.read_bytes()
        if b"\0" in raw[:4096]:
            raise ToolError(f"{path} looks like a binary file")
        lines = raw.decode("utf-8", errors="replace").splitlines()
        offset = max(int(args.get("offset") or 1), 1)
        limit = max(int(args.get("limit") or 400), 1)
        chosen = lines[offset - 1 : offset - 1 + limit]
        if not chosen:
            return f"(file has {len(lines)} lines; nothing at line {offset})"
        width = len(str(offset + len(chosen)))
        body = "\n".join(
            f"{n:>{width}}  {line}" for n, line in enumerate(chosen, start=offset)
        )
        remaining = len(lines) - (offset - 1 + len(chosen))
        if remaining > 0:
            body += f"\n... ({remaining} more lines; read again with offset)"
        return truncate(body, max(ctx.output_limit * 3, 12000))


class WriteFileTool(Tool):
    name = "write_file"
    description = "Create a file or replace its whole contents."
    parameters = _obj(
        ["path", "content"],
        path=_str("File path"),
        content=_str("The complete new contents"),
    )
    default_kind = "write"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        path = ctx.resolve(str(args["path"]))
        existed = path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        content = str(args["content"])
        if existed and uses_crlf(path) and "\r\n" not in content:
            content = content.replace("\n", "\r\n")
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        verb = "Replaced" if existed else "Created"
        return f"{verb} {path} ({len(content.splitlines())} lines)"


class EditFileTool(Tool):
    name = "edit_file"
    description = (
        "Replace exact text in a file. old_text must match the file exactly, "
        "including indentation, and appear once unless replace_all is true."
    )
    parameters = _obj(
        ["path", "old_text", "new_text"],
        path=_str("File path"),
        old_text=_str("Exact text to find"),
        new_text=_str("Replacement text"),
        replace_all={"type": "boolean", "description": "Replace every match"},
    )
    default_kind = "write"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        path = ctx.resolve(str(args["path"]))
        if not path.is_file():
            raise ctx.missing("file", path)
        old, new = str(args["old_text"]), str(args["new_text"])
        if not old:
            raise ToolError("old_text is empty; use write_file to create a file")
        with path.open(encoding="utf-8", newline="") as handle:
            text = handle.read()
        if "\r\n" in text:
            # The model writes \n; match and keep the file's Windows line endings.
            crlf_old = _to_crlf(old)
            if crlf_old in text:
                old, new = crlf_old, _to_crlf(new)
        count = text.count(old)
        loose = ""
        if count == 0:
            # Small models miscount blank lines (PEP 8 puts two between
            # functions), so try again ignoring them, and trailing spaces.
            pattern = _loose_pattern(old)
            count = len(pattern.findall(text)) if pattern else 0
            if count == 0:
                raise ToolError(
                    "old_text was not found; read the file and copy it exactly"
                )
            loose = ", matched ignoring blank lines"
        if count > 1 and not args.get("replace_all"):
            raise ToolError(
                f"old_text appears {count} times; add surrounding lines to make it "
                "unique, or set replace_all"
            )
        if loose:
            assert pattern is not None
            if "\r\n" in text:
                new = _to_crlf(new)
            text = pattern.sub(lambda _: new, text)
        else:
            text = text.replace(old, new)
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        plural = "s" if count > 1 else ""
        return f"Edited {path} ({count} replacement{plural}{loose})"


def _loose_pattern(old: str) -> re.Pattern[str] | None:
    """A regex for old that allows any number of blank lines between its lines.

    Trailing spaces and Windows line endings are allowed too. Returns None when
    old has fewer than two non-blank lines, where this would match nothing new.
    """
    lines = [line.rstrip() for line in old.replace("\r\n", "\n").split("\n")]
    lines = [line for line in lines if line.strip()]
    if len(lines) < 2:
        return None
    line_break = r"[ \t]*\r?\n(?:[ \t]*\r?\n)*"
    return re.compile(line_break.join(re.escape(line) for line in lines))


def uses_crlf(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return b"\r\n" in handle.read(8192)
    except OSError:
        return False


def _to_crlf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\n", "\r\n")


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:  # a broken symlink, or a file deleted mid-walk
        return 0.0


def _walk_files(root: Path) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for filename in sorted(filenames):
            yield Path(dirpath) / filename


class GlobTool(Tool):
    name = "glob"
    description = "Find files by name pattern, such as **/*.py. Newest first."
    parameters = _obj(
        ["pattern"],
        pattern=_str("Glob pattern"),
        path=_str("Folder to search (default: working directory)"),
    )
    limit = 200

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        root = ctx.resolve(str(args.get("path") or "."))
        if not root.is_dir():
            raise ctx.missing("folder", root)
        pattern = str(args["pattern"])
        matches = [
            p
            for p in _walk_files(root)
            if _glob_match(p.relative_to(root).as_posix(), pattern)
        ]
        if not matches:
            return "No files matched."
        matches.sort(key=_mtime, reverse=True)
        lines = [str(p.relative_to(root)) for p in matches[: self.limit]]
        if len(matches) > self.limit:
            lines.append(f"... and {len(matches) - self.limit} more")
        return "\n".join(lines)


def _glob_match(relative: str, pattern: str) -> bool:
    if "/**/" in pattern and _glob_match(relative, pattern.replace("/**/", "/")):
        return True  # src/**/*.py matches src/a.py too
    if pattern.startswith("**/"):
        # **/x matches x at the top level too.
        return fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(
            relative, pattern[3:]
        )
    if "/" not in pattern:
        return fnmatch.fnmatch(relative.rsplit("/", 1)[-1], pattern)
    return fnmatch.fnmatch(relative, pattern)


class GrepTool(Tool):
    name = "grep"
    description = "Search file contents with a regular expression."
    parameters = _obj(
        ["pattern"],
        pattern=_str("Regular expression"),
        path=_str("File or folder (default: working directory)"),
        include=_str("Only files matching this glob, such as *.py"),
        ignore_case={"type": "boolean", "description": "Case-insensitive"},
    )
    limit = 100

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        try:
            regex = re.compile(
                str(args["pattern"]), re.IGNORECASE if args.get("ignore_case") else 0
            )
        except re.error as exc:
            raise ToolError(f"invalid regular expression: {exc}") from exc
        root = ctx.resolve(str(args.get("path") or "."))
        if not root.exists():
            raise ctx.missing("file or folder", root)
        include = args.get("include")
        files = [root] if root.is_file() else _walk_files(root)
        base = root.parent if root.is_file() else root
        results: list[str] = []
        for file in files:
            if include and not fnmatch.fnmatch(file.name, str(include)):
                continue
            for number, line in _text_lines(file):
                if regex.search(line):
                    results.append(
                        f"{file.relative_to(base)}:{number}: {line.strip()[:300]}"
                    )
                    if len(results) >= self.limit:
                        results.append(
                            "... (more matches not shown; narrow the search)"
                        )
                        return "\n".join(results)
        return "\n".join(results) if results else "No matches."


def _text_lines(path: Path) -> Iterator[tuple[int, str]]:
    try:
        if path.stat().st_size > 2 * 1024 * 1024:
            return
        with path.open("rb") as handle:
            if b"\0" in handle.read(2048):
                return
        with path.open(encoding="utf-8", errors="replace") as handle:
            yield from enumerate(handle, start=1)
    except OSError:
        return


# ---------------------------------------------------------------------------
# Web
# ---------------------------------------------------------------------------


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "head"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "section", "article"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self._skipping += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self._skipping:
            self._skipping -= 1

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.parts.append(data)

    def text(self) -> str:
        joined = "".join(self.parts)
        joined = re.sub(r"[ \t\r\f\v]+", " ", joined)
        return re.sub(r"\n\s*\n+", "\n\n", joined).strip()


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return parser.text()


class WebFetchTool(Tool):
    name = "web_fetch"
    description = "Download a web page and return its text."
    parameters = _obj(["url"], url=_str("http or https URL"))
    default_kind = "network"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        url = str(args["url"])
        if not url.startswith(("http://", "https://")):
            raise ToolError("only http and https URLs can be fetched")
        try:
            with httpx.Client(
                follow_redirects=True,
                timeout=30,
                transport=ctx.http_transport,
                headers={"User-Agent": "hearth-assistant/0.2"},
            ) as client:
                response = client.get(url)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise ToolError(f"could not fetch {url}: {exc}") from exc
        if response.status_code >= 400:
            raise ToolError(f"{url} returned HTTP {response.status_code}")
        content_type = response.headers.get("content-type", "")
        text = html_to_text(response.text) if "html" in content_type else response.text
        return truncate(f"[{response.url}]\n{text}", ctx.output_limit)


# ---------------------------------------------------------------------------
# Planning and memory
# ---------------------------------------------------------------------------


class TodoTool(Tool):
    name = "todo_write"
    description = (
        "Keep a checklist for multi-step work. Send the whole list each time; "
        "status is pending, in_progress or done."
    )
    parameters = _obj(
        ["todos"],
        todos={
            "type": "array",
            "items": _obj(
                ["content", "status"],
                content=_str("The task"),
                status={"type": "string", "enum": ["pending", "in_progress", "done"]},
            ),
        },
    )

    def summary(self, args: dict[str, Any]) -> str:
        todos = args.get("todos")
        # A model can send anything here; `run` tells it what is wrong.
        return f"{len(todos)} items" if isinstance(todos, list) else ""

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        todos = args.get("todos")
        if not isinstance(todos, list):
            raise ToolError("todos must be a list")
        ctx.todos = [
            {
                "content": str(t.get("content", "")),
                "status": str(t.get("status", "pending")),
            }
            for t in todos
            if isinstance(t, dict)
        ]
        return format_todos(ctx.todos)


def format_todos(todos: list[dict[str, str]]) -> str:
    if not todos:
        return "(no todos)"
    marks = {"done": "[x]", "in_progress": "[>]"}
    return "\n".join(f"{marks.get(t['status'], '[ ]')} {t['content']}" for t in todos)


class RememberTool(Tool):
    name = "remember"
    description = (
        "Save a lasting fact about the user or their preferences, to recall in "
        "future sessions. Only for things worth knowing next time."
    )
    parameters = _obj(["fact"], fact=_str("The fact, in one sentence"))
    default_kind = "memory"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        fact = " ".join(str(args["fact"]).split())
        if not fact:
            raise ToolError("fact is empty")
        ctx.memory_path.parent.mkdir(parents=True, exist_ok=True)
        with ctx.memory_path.open("a", encoding="utf-8") as handle:
            handle.write(f"- {fact} ({datetime.now():%Y-%m-%d})\n")
        return f"Remembered: {fact}"


DEFAULT_TOOLS: tuple[Callable[[], Tool], ...] = (
    BashTool,
    ReadFileTool,
    WriteFileTool,
    EditFileTool,
    GlobTool,
    GrepTool,
    WebFetchTool,
    TodoTool,
    RememberTool,
)


def default_tools() -> dict[str, Tool]:
    tools = [factory() for factory in DEFAULT_TOOLS]
    return {tool.name: tool for tool in tools}
