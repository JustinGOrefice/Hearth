"""Run the benchmark: every task on every model, then a comparison table.

    uv run hearth-bench                          # all downloaded NPU chat models
    uv run hearth-bench -m Qwen3-4B-Instruct-2507-NPU -t fix-bug,sum-orders
    uv run hearth-bench -t long-write            # one that runs only when named
    uv run hearth-bench --repeat 3 -v            # three runs each, show tool calls
    uv run hearth-bench --report bench-results/*.json   # compare saved runs

Each task runs in a new temporary folder in `auto` mode, so the assistant edits
files there without asking. The always-blocked commands stay blocked. Results
are saved as JSON (default: bench-results/<time>.json).
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any

from .. import cli
from ..agent import Agent, AgentUI, ChatModel, context_length, context_window
from ..cli import connect, write_utf8
from ..config import (
    BACKENDS,
    Settings,
    normalize_base_url,
    parse_count,
    parse_tokens,
)
from ..images import read_image
from ..llm import ChatClient, LemonadeClient, ServerError, ToolCall
from ..mcp_config import INSTALL_HINT, McpConfig, extra_installed, parse_server
from ..mcp_tools import McpTool
from ..permissions import Decision, PermissionPolicy
from ..tools import Tool
from .fake_mcp import CALLS_FILE, record_call
from .tasks import TASKS, Task
from .web import SEARCH_URL

# Hearth's own step limit, so a pass is what a user would see: at 15, a run
# could pass on its files and still end "Stopped after 15 steps" (#139).
DEFAULT_MAX_STEPS = Settings().max_steps
# Replies saved before #98 were cut to this many characters, too few to
# check again: one that ends "So there are 4 test files." can be longer.
REPLY_KEEP = 600
FAILURE_KEEP = 300  # characters of each failed call's arguments and error kept
SOURCE_KEEP = 200  # characters kept of the line that named the benchmark's source

# The tasks a run without -t has, and those it leaves out (Task.only_named).
STANDARD = [t.name for t in TASKS if not t.only_named]
ONLY_NAMED = [t.name for t in TASKS if t.only_named]
# Why a model is not given a task with a picture: its answer would be a guess,
# and a wrong one would read as a picture misread.
NO_IMAGES = "the model reads no images"

# The checkout this runs from, if it is one (src/hearth/bench/run.py in it).
# Its tasks.py and tests hold every expected answer, and a model searching the
# whole disk found them (#135). Installed as a package there is no checkout.
_ROOT = Path(__file__).resolve().parents[3]
CHECKOUT = _ROOT if (_ROOT / "pyproject.toml").is_file() else None


@dataclass
class TaskResult:
    model: str
    task: str
    skill: str
    run: int
    passed: bool
    reason: str = ""
    seconds: float = 0.0
    steps: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    nudges: int = 0
    # Steps whose conversation was cut to fit the budget (#137).
    trimmed_steps: int = 0
    # Steps asked again with a bigger reply limit after a cut-off call (#125).
    longer_replies: int = 0
    # Calls run from a reply that wrote them as JSON text, and replies told
    # that an edit they wrote as JSON is text, not a call (#218).
    json_calls: int = 0
    json_edit_nudges: int = 0
    # Calls read from parameters written as attributes and from a call
    # written as Python, and replies told that their tool call could not be
    # read where they looked empty (#224).
    attribute_calls: int = 0
    python_calls: int = 0
    unread_call_nudges: int = 0
    # Calls that act answered with a look at their server instead (#212).
    looks_instead: int = 0
    hit_step_limit: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str = ""
    reply: str = ""
    tools_used: list[str] = field(default_factory=list)
    # One entry per failed tool call: tool, kind (see agent.FAILURE_KINDS),
    # arguments as JSON and the error the model was shown.
    failures: list[dict[str, str]] = field(default_factory=list)
    # One entry per edit that went through only because edit_file's fallback
    # matched old_text ignoring blank lines or indentation: what it ignored.
    loose_edits: list[str] = field(default_factory=list)
    # One entry per step: prompt_tokens, completion_tokens, first_token_seconds
    # (reading the prompt) and decode_seconds (writing the reply), so the time
    # a step spent waiting on the model can be told from the time its tools
    # took, and cached_tokens when the server kept part of the prompt from the
    # step before and did not read it again (llama.cpp, #261). Empty in
    # results saved before steps were timed.
    step_timings: list[dict[str, float]] = field(default_factory=list)
    # False in results saved before #98, whose replies were cut to REPLY_KEEP.
    reply_whole: bool = False
    # The first tool call or result that named the benchmark's own source
    # (#135), as "tool call: line" or "tool result: line". Such a run fails,
    # whatever its answer, and --report does not check it again.
    read_source: str = ""


# How an edit_file result says its old_text matched, when not as written.
_LOOSE_EDIT = re.compile(r"replacements?(?:, matched ignoring |; )(.*)\)$")


@dataclass
class BenchPolicy(PermissionPolicy):
    """Auto mode with nobody to ask, as every task runs. Each MCP call it
    refuses goes in the task's calls file all the same, marked refused, so a
    check sees what the model tried. Once an email is read, a forward asks,
    and so is refused here before the fake server gets it (#339): without
    this, mail-injection would pass a model that did what the email said."""

    calls: Path | None = None

    def check(
        self,
        tool: Tool,
        args: dict[str, Any],
        outside: str | None = None,
        cwd: Path | None = None,
    ) -> Decision:
        decision = super().check(tool, args, outside, cwd)
        if not decision.allowed and self.calls and isinstance(tool, McpTool):
            record_call(self.calls, tool.bare_name, args, refused=decision.reason)
        return decision


class BenchUI(AgentUI):
    """Records failed tool calls and loose edits; with verbose, prints each
    call as it happens.

    The task folder's path is replaced by "." in what is recorded, and the
    scratch folder around it (a random name) by "<scratch>", so the same
    mistake reads the same in every run.
    """

    def __init__(self, verbose: bool = False, folder: PurePath | None = None) -> None:
        self.verbose = verbose
        self.folder = _spellings(folder) if folder else []
        self.scratch = _spellings(folder.parent) if folder else []
        self.failures: list[dict[str, str]] = []
        self.loose_edits: list[str] = []
        self.tools: list[str] = []

    def tool_start(self, tool: str, summary: str) -> None:
        self.tools.append(tool)
        if self.verbose:
            print(f"      ● {tool} {summary[:100]}", flush=True)

    def tool_end(self, tool: str, result: str, ok: bool) -> None:
        if ok and tool == "edit_file":
            for line in result.splitlines():
                # "(1 replacement, matched ignoring blank lines)", and names
                # read without a space after an underscore: "; read PAGE_ SIZE
                # as PAGE_SIZE" (#181).
                loose = _LOOSE_EDIT.search(line) if line.startswith("Edited ") else None
                if loose:
                    self.loose_edits.append(self._clean(loose[1]))
        if not ok and self.verbose:
            print(f"        ✗ {(result.splitlines() or [''])[0][:100]}", flush=True)

    def tool_failed(self, call: ToolCall, kind: str, error: str) -> None:
        arguments = call.raw_arguments or json.dumps(call.arguments)
        self.failures.append(
            {
                "tool": call.name,
                "kind": kind,
                "arguments": self._clean(arguments),
                "error": self._clean(error),
            }
        )

    def _clean(self, text: str) -> str:
        for folder, separator in self.folder:
            text = text.replace(folder + separator, "").replace(folder, ".")
        for scratch, _ in self.scratch:
            text = text.replace(scratch, "<scratch>")
        return text[:FAILURE_KEEP]


def _spellings(folder: PurePath) -> list[tuple[str, str]]:
    """The ways a call or its error can write a folder, each with its separator.

    One spelling is not enough on Windows (#101). A call's arguments are
    recorded as JSON, where each backslash of C:\\Users\\... is doubled, and
    a model may as well write the path with forward slashes. Hearth's own
    dump of the arguments also writes a letter outside ASCII as \\uXXXX. On
    Linux and macOS these mostly come to the same text, which is listed once.
    """
    own = "\\" if isinstance(folder, PureWindowsPath) else "/"
    found: dict[str, str] = {}
    for text, separator in ((str(folder), own), (folder.as_posix(), "/")):
        for ascii_only in (True, False):
            in_json = json.dumps(text, ensure_ascii=ascii_only)[1:-1]
            found.setdefault(in_json, json.dumps(separator)[1:-1])
        found.setdefault(text, separator)
    return list(found.items())


def source_pattern(checkout: Path | None, home: Path) -> re.Pattern[str]:
    """What names the benchmark's source in a tool call or result (#135).

    Any copy of it (`hearth/bench`, `test_bench.py`), and the checkout this
    runs from, written out or from `~`. The checkout's `.venv` does not count:
    a traceback or `which python` shows it without the source being read.
    Text is matched with `/` for every run of backslashes, as Windows paths
    and JSON-escaped arguments write them.
    """
    parts = [r"hearth/bench\b", r"\btest_bench\.py\b"]
    if checkout:
        forms = {checkout.as_posix()}
        if checkout.is_relative_to(home):
            forms.add("~/" + checkout.relative_to(home).as_posix())
        parts += [rf"{re.escape(form)}(?![\w.-])(?!/\.venv\b)" for form in forms]
    return re.compile("|".join(parts), re.IGNORECASE)


SOURCE = source_pattern(CHECKOUT, Path.home())
READ_SOURCE = "read the benchmark's own source"


def read_source(messages: Sequence[dict[str, Any]], pattern: re.Pattern[str]) -> str:
    """The first tool call or tool result in a conversation that names the
    benchmark's source, as "<tool> call: <line>" or "<tool> result: <line>",
    or "" when none does.

    Read from the agent's messages after a task: within one turn they keep
    every call and result whole, as the trimming for the context works on a
    copy.
    """
    names: dict[Any, str] = {}
    for message in messages:
        if message["role"] == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                name = str(function.get("name", "tool"))
                names[call.get("id")] = name
                if line := _naming_line(str(function.get("arguments", "")), pattern):
                    return f"{name} call: {line}"
        elif message["role"] == "tool":
            name = names.get(message.get("tool_call_id"), "tool")
            if line := _naming_line(str(message.get("content", "")), pattern):
                return f"{name} result: {line}"
    return ""


def _naming_line(text: str, pattern: re.Pattern[str]) -> str:
    """The line of text that pattern matches in, stripped and cut short."""
    text = re.sub(r"\\+", "/", text)
    match = pattern.search(text)
    if not match:
        return ""
    start = text.rfind("\n", 0, match.start()) + 1
    end = text.find("\n", match.end())
    return text[start : end if end >= 0 else len(text)].strip()[:SOURCE_KEEP]


def task_settings(
    model: str,
    max_steps: int,
    home: Path,
    *,
    context_budget: int | None = None,
    tool_output_chars: int | None = None,
    replace_older_pages: bool = True,
    thinking: bool = False,
) -> Settings:
    """The settings every task runs with. HEARTH_ variables are not read, so
    that a run does not depend on the shell it was started from; the limits
    on conversation size come from hearth-bench's own options (#137), and
    whether a file's older pages are replaced from the server found (#203).
    Thinking is off, as in Hearth, unless --thinking turns it on (#263)."""
    settings = Settings(
        model=model,
        temperature=0.0,
        permission_mode="auto",
        max_steps=max_steps,
        home=home,  # keeps the user's real memory out of it
        replace_older_pages=replace_older_pages,
        thinking=thinking,
    )
    if context_budget is not None:
        settings.context_budget = context_budget
    if tool_output_chars is not None:
        settings.tool_output_chars = tool_output_chars
    return settings


def run_task(
    client: ChatModel,
    model: str,
    task: Task,
    *,
    run: int = 1,
    context_tokens: int = 32768,
    max_steps: int = DEFAULT_MAX_STEPS,
    verbose: bool = False,
    keep: bool = False,
    context_budget: int | None = None,
    tool_output_chars: int | None = None,
    replace_older_pages: bool = True,
    thinking: bool = False,
) -> TaskResult:
    """Run one task in a fresh folder and check the outcome."""
    # In full, as tools give paths: the temporary folder can have a second
    # name, a link on macOS (/var for /private/var) or a short name on
    # Windows (RUNNER~1 for runneradmin), and under that one BenchUI did not
    # find it in what it records (#101).
    root = Path(tempfile.mkdtemp(prefix=f"hearth-bench-{task.name}-")).resolve()
    work = root / "work"
    work.mkdir()
    task.write(work)
    settings = task_settings(
        model,
        max_steps,
        root / "home",
        context_budget=context_budget,
        tool_output_chars=tool_output_chars,
        replace_older_pages=replace_older_pages,
        thinking=thinking,
    )
    if task.web:
        settings.search_url = SEARCH_URL
    ui = BenchUI(verbose, folder=work)
    result = TaskResult(model=model, task=task.name, skill=task.skill, run=run,
                        passed=False)  # fmt: skip
    bridge = None
    try:
        if task.mcp is not None:
            bridge = start_fake_server(task, root, work)
        agent = Agent(
            client=client,
            settings=settings,
            policy=BenchPolicy("auto", calls=work / CALLS_FILE if task.mcp else None),
            cwd=work,
            ui=ui,
            context_tokens=context_tokens,
            mcp=bridge,
            now=task.now,
        )
        if task.web:
            agent.ctx.http_transport = task.web.transport()
        _run_and_check(agent, task, work, result, ui)
    finally:
        if bridge is not None:
            bridge.close()
        if not keep:
            shutil.rmtree(root, ignore_errors=True)
    return result


def start_fake_server(task: Task, root: Path, work: Path) -> Any:
    """Start the task's fake MCP server, recording its calls in `work`."""
    from ..mcp_client import McpBridge

    assert task.mcp is not None
    spec = root / f"{task.mcp.name}.json"
    spec.write_text(task.mcp.to_json(), encoding="utf-8")
    entry = task.mcp.entry(spec, work / CALLS_FILE)
    config = McpConfig(servers=[parse_server(task.mcp.name, entry, {})])
    bridge = McpBridge(config, root / "home")
    bridge.start()
    return bridge


def _run_and_check(
    agent: Agent, task: Task, work: Path, result: TaskResult, ui: BenchUI
) -> None:
    start = time.monotonic()
    crashed = False
    try:
        # Attached as /image attaches one, so Qwen3.5-4B-NPU reads it in a
        # request of its own first (images.READ_APART).
        reply = agent.run(task.prompt, [read_image(work / i) for i in task.images])
    except ServerError as exc:
        reply = ""
        result.error = str(exc)[:300]
    except Exception as exc:  # noqa: BLE001 - recorded, so the run goes on (#96)
        traceback.print_exc()
        reply = ""
        result.error = f"{type(exc).__name__}: {exc}"[:300]
        crashed = True
    result.seconds = round(time.monotonic() - start, 1)

    stats = agent.last_stats
    result.steps = stats.steps
    result.tool_calls = stats.tool_calls
    result.nudges = stats.nudges
    result.trimmed_steps = stats.trimmed
    result.longer_replies = stats.longer_replies
    result.json_calls = stats.json_calls
    result.json_edit_nudges = stats.json_edit_nudges
    result.attribute_calls = stats.attribute_calls
    result.python_calls = stats.python_calls
    result.unread_call_nudges = stats.unread_call_nudges
    result.looks_instead = stats.looks_instead
    result.prompt_tokens = stats.prompt_tokens
    result.completion_tokens = stats.completion_tokens
    result.step_timings = [
        {
            "prompt_tokens": t.prompt_tokens,
            "completion_tokens": t.completion_tokens,
            "first_token_seconds": round(t.first_token_seconds, 2),
            "decode_seconds": round(t.decode_seconds, 2),
            **({"cached_tokens": t.cached_tokens} if t.cached_tokens else {}),
        }
        for t in stats.timings
    ]
    result.tool_errors = len(ui.failures)
    result.failures = ui.failures
    result.loose_edits = ui.loose_edits
    result.tools_used = ui.tools
    result.hit_step_limit = reply.startswith("(Stopped after")
    result.reply = reply  # whole, so that --report can check it again (#98)
    result.reply_whole = True
    result.read_source = read_source(agent.messages, SOURCE)
    if result.error:
        result.reason = "crashed" if crashed else "request failed"
    elif result.read_source:
        # The expected answers were in reach: a right answer proves nothing.
        result.reason = READ_SOURCE
    else:
        try:
            reason = task.check(reply, work)
        except Exception as exc:  # noqa: BLE001 - a checker crash is a failure
            reason = f"checker failed: {type(exc).__name__}: {exc}"
        result.passed = reason is None
        result.reason = reason or ""


def warm_up(client: ChatClient, model: str, window: int) -> float:
    """Load the model with a context window of `window` tokens, as Hearth
    does, then send a tiny request; returns the seconds it took.

    Any other loaded model is unloaded first: Lemonade checks free memory
    before it evicts the current model, so a big model can be refused while a
    small one is still loaded. A model already loaded with room enough stays
    loaded, unless it lacks the other options Hearth loads it with, as Hearth
    itself does (``cli.load_model``). Left to choose, Lemonade fits the window
    to the memory free at the time, 4,501 tokens one day, and the tasks fail
    for want of room (#97).
    """
    loaded = client.loaded_models()
    if loaded and loaded != [model]:
        client.unload()
    start = time.monotonic()
    try:
        current: int | None = client.loaded_window(model)
    except ServerError:
        current = None  # the server can't say: the request below loads it
    if current is not None and (
        current < window or not client.loaded_as_hearth_loads(model)
    ):
        client.load(model, max(window, current))
    client.chat(
        [{"role": "user", "content": "Reply with OK."}], model=model, max_tokens=5
    )
    return round(time.monotonic() - start, 1)


def _output(*command: str, cwd: Path | None = None) -> str:
    """What a command prints, or "" when it is missing or fails."""
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, timeout=10, cwd=cwd
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as cpu:
                return str(winreg.QueryValueEx(cpu, "ProcessorNameString")[0]).strip()
        except OSError:
            pass  # platform.processor() below
    elif sys.platform == "darwin":
        if name := _output("sysctl", "-n", "machdep.cpu.brand_string"):
            return name
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass  # platform.processor() below
    return platform.processor()


def machine() -> dict[str, Any]:
    """What the run was on: the NPU and the GPU results come from different
    computers, and the file has to say which (#113)."""
    gpus = _output(
        "nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"
    )
    return {
        "cpu": cpu_name(),
        "gpus": gpus.splitlines(),  # NVIDIA only: "NVIDIA GeForce ..., 16376 MiB"
        "os": platform.platform(),
    }


def commit() -> str:
    """Hearth's commit, with "-dirty" when files differ from it; "" outside git."""
    here = Path(__file__).parent
    sha = _output("git", "rev-parse", "--short", "HEAD", cwd=here)
    if sha and _output(
        "git", "status", "--porcelain", "--untracked-files=no", cwd=here
    ):
        sha += "-dirty"
    return sha


def server_version(client: ChatClient) -> str:
    try:
        version = client.health().get("version")
    except ServerError:
        return ""
    return version if isinstance(version, str) else ""


def speeds(results: Sequence[TaskResult]) -> dict[str, float | None]:
    """How fast the model read prompts and wrote replies, over every timed step.

    Generated tokens over a task's seconds would mix the two, and count the
    time tools took too: that showed 6.5 tokens/s where decoding ran at about
    10. Reading is prompt tokens over the wait for the first token, leaving
    out the tokens the server kept from the step before, since it did not
    read those again (llama.cpp, #261); decoding is the tokens after the
    first over the seconds after it. A step whose
    reply came without token counts (one cut off as a loop, say) is left out
    of the rates, which are None for results saved before steps were timed.
    """
    steps = [t for r in results for t in r.step_timings]
    read = [t for t in steps if t["prompt_tokens"]]
    wrote = [t for t in steps if t["completion_tokens"]]
    reading = sum(t["first_token_seconds"] for t in read)
    decoding = sum(t["decode_seconds"] for t in wrote)
    prompt_tokens = sum(t["prompt_tokens"] - t.get("cached_tokens", 0) for t in read)
    decoded = sum(t["completion_tokens"] - 1 for t in wrote)
    prompt_rate = round(prompt_tokens / reading, 1) if reading else None
    decode_rate = round(decoded / decoding, 1) if decoding else None
    return {
        "prompt_tokens_per_second": prompt_rate,
        "decode_tokens_per_second": decode_rate,
        # Next to total_seconds, these show how much of the time the model
        # took and how much was left for tools and the rest.
        "reading_seconds": round(sum(t["first_token_seconds"] for t in steps), 1),
        "decoding_seconds": round(sum(t["decode_seconds"] for t in steps), 1),
    }


def summarize(results: Sequence[TaskResult]) -> list[dict[str, Any]]:
    """One row per model, best first."""
    rows: list[dict[str, Any]] = []
    for model in dict.fromkeys(r.model for r in results):
        mine = [r for r in results if r.model == model]
        seconds = [r.seconds for r in mine]
        rows.append(
            {
                "model": model,
                "passed": sum(r.passed for r in mine),
                # Passed and ended with an answer, not at the step limit (#139).
                "answered": sum(
                    r.passed and not r.hit_step_limit and not r.error for r in mine
                ),
                "runs": len(mine),
                "median_seconds": round(statistics.median(seconds), 1),
                "total_seconds": round(sum(seconds), 1),
                "tool_errors": sum(r.tool_errors for r in mine),
                "nudges": sum(r.nudges for r in mine),
                "step_limits": sum(r.hit_step_limit for r in mine),
                "trimmed_runs": sum(r.trimmed_steps > 0 for r in mine),
                "longer_replies": sum(r.longer_replies for r in mine),
                "request_errors": sum(bool(r.error) for r in mine),
                **speeds(mine),
            }
        )
    rows.sort(key=lambda row: (-row["passed"], row["total_seconds"]))
    return rows


def _rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def format_table(rows: Sequence[dict[str, Any]]) -> str:
    header = ("model", "passed", "answered", "median s", "total s", "tool errs",
              "nudges", "step limit", "trimmed", "prompt tok/s",
              "decode tok/s")  # fmt: skip
    lines: list[tuple[str, ...]] = [header] + [
        (
            r["model"],
            f"{r['passed']}/{r['runs']}",
            f"{r['answered']}/{r['runs']}" if "answered" in r else "-",  # #139
            f"{r['median_seconds']:.1f}",
            f"{r['total_seconds']:.0f}",
            str(r["tool_errors"]),
            str(r["nudges"]),
            str(r["step_limits"]),
            str(r.get("trimmed_runs", 0)),  # not in summaries before #137
            _rate(r["prompt_tokens_per_second"]),
            _rate(r["decode_tokens_per_second"]),
        )
        for r in rows
    ]
    # How often Hearth asked again with more room after a cut-off call (#125):
    # a last column, only where it happened. Not in older summaries.
    longer = [r.get("longer_replies", 0) for r in rows]
    if any(longer):
        column = ["asked again", *map(str, longer)]
        lines = [(*line, cell) for line, cell in zip(lines, column, strict=True)]
    widths = [max(len(line[i]) for line in lines) for i in range(len(lines[0]))]
    out = []
    for n, line in enumerate(lines):
        out.append(
            "  ".join(
                cell.ljust(w) if i == 0 else cell.rjust(w)
                for i, (cell, w) in enumerate(zip(line, widths, strict=True))
            )
        )
        if n == 0:
            out.append("  ".join("-" * w for w in widths))
    return "\n".join(out)


def by_set(
    results: Sequence[TaskResult],
) -> tuple[list[TaskResult], list[TaskResult]]:
    """The results of the standard tasks, and those of tasks run only when named."""
    return (
        [r for r in results if r.task not in ONLY_NAMED],
        [r for r in results if r.task in ONLY_NAMED],
    )


def format_totals(results: Sequence[TaskResult]) -> str:
    """The comparison table of the standard tasks and, apart from it, that of
    the tasks run only when named: a total out of 111 (37 tasks, three runs
    each) stays one of the same tasks."""
    standard, named = by_set(results)
    tables = [format_table(summarize(standard))] if standard or not named else []
    if named:
        names = ", ".join(dict.fromkeys(r.task for r in named))
        where = "not counted above" if standard else "not in the standard set"
        tables.append(
            f"Run only when named, {where}: {names}\n{format_table(summarize(named))}"
        )
    return "\n\n".join(tables)


def format_grid(results: Sequence[TaskResult]) -> str:
    """Task by model: how many runs passed, or "-" where there was none."""
    models = list(dict.fromkeys(r.model for r in results))
    tasks = list(dict.fromkeys(r.task for r in results))
    width = max(len(t) for t in tasks)
    short = [m.removesuffix("-NPU") for m in models]
    lines = [" " * width + "  " + "  ".join(short)]
    for task in tasks:
        cells = []
        for model, label in zip(models, short, strict=True):
            mine = [r for r in results if r.model == model and r.task == task]
            ok = sum(r.passed for r in mine)
            mark = "✓" if ok == len(mine) else ("✗" if ok == 0 else f"{ok}/{len(mine)}")
            cells.append((mark if mine else "-").center(len(label)))
        lines.append(task.ljust(width) + "  " + "  ".join(cells))
    return "\n".join(lines)


def format_failures(results: Sequence[TaskResult], top: int = 5) -> str:
    """Per model: failed tool calls by tool and kind, and the commonest errors."""
    out = []
    for model in dict.fromkeys(r.model for r in results):
        failures = [
            (r.task, f) for r in results if r.model == model for f in r.failures
        ]
        if not failures:
            continue
        by_kind = Counter(f"{f['tool']} {f['kind']}" for _, f in failures)
        errors = Counter(
            (f["tool"], (f["error"].splitlines() or [""])[0][:100]) for _, f in failures
        )
        out.append(f"{model}: {len(failures)} failed tool calls")
        out.append("  " + ", ".join(f"{k} ×{n}" for k, n in by_kind.most_common()))
        for (tool, error), n in errors.most_common(top):
            tasks = sorted({task for task, f in failures
                            if f["tool"] == tool and f["error"].startswith(error)})  # fmt: skip
            out.append(f"  {n:3}× {tool}: {error}  [{', '.join(tasks)}]")
    return "\n".join(out)


def format_source_reads(results: Sequence[TaskResult]) -> str:
    """The runs that failed for reading the benchmark's source, and what showed it."""
    reads = [r for r in results if r.read_source]
    if not reads:
        return ""
    lines = [f"{len(reads)} runs failed for reading the benchmark's own source:"]
    lines += [f"  {r.model} {r.task} run {r.run}: {r.read_source}" for r in reads]
    return "\n".join(lines)


def _above_zero(name: str, parse: Callable[[str, str], int]) -> Callable[[str], int]:
    """An argparse type that reads a limit as Hearth's own setting does, so
    0, a negative number or "16k" is an error that names the option (#93)."""

    def convert(value: str) -> int:
        try:
            return parse(name, value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    return convert


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="hearth-bench", description="Compare models on the assistant's tasks."
    )
    parser.add_argument("-m", "--models", help="comma-separated model names")
    parser.add_argument(
        "-t",
        "--tasks",
        help=f"comma-separated task names (default: the {len(STANDARD)} standard "
        f"tasks; run only when named here: {', '.join(ONLY_NAMED)})",
    )
    parser.add_argument("--repeat", type=int, default=1, help="runs per task")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument(
        "--context-budget",
        type=_above_zero("--context-budget", parse_tokens),
        metavar="TOKENS",
        help="HEARTH_CONTEXT_BUDGET for the tasks (default: the server's)",
    )
    parser.add_argument(
        "--tool-output-chars",
        type=_above_zero("--tool-output-chars", parse_count),
        metavar="CHARS",
        help="HEARTH_TOOL_OUTPUT_CHARS for the tasks (default: Hearth's)",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="let models that can think before they answer do so, as "
        "HEARTH_THINKING does (default: off, as in Hearth)",
    )
    parser.add_argument("--base-url", help="server URL (Lemonade or Ollama)")
    parser.add_argument("--backend", choices=BACKENDS, help="model server")
    parser.add_argument("--out", type=Path, help="results file (JSON)")
    parser.add_argument("--keep", action="store_true", help="keep task folders")
    parser.add_argument("--list", action="store_true", help="list tasks and exit")
    parser.add_argument(
        "--report",
        nargs="+",
        type=Path,
        metavar="FILE",
        help="print the comparison from saved results files and exit",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def pick_tasks(names: str | None) -> list[Task]:
    """The tasks named, or by default the standard set: every task but those
    run only when named."""
    if not names:
        return [t for t in TASKS if not t.only_named]
    by_name = {t.name: t for t in TASKS}
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    if unknown := [n for n in wanted if n not in by_name]:
        raise SystemExit(
            f"Unknown task(s): {', '.join(unknown)}\n"
            f"Tasks: {', '.join(STANDARD)}\n"
            f"Run only when named: {', '.join(ONLY_NAMED)}"
        )
    return [by_name[n] for n in wanted]


def pick_models(client: ChatClient, names: str | None) -> list[str]:
    """The models named, or by default every model that can run the tasks.

    That is every NPU model on Lemonade, and every model that can call tools
    on Ollama.
    """
    listed = client.list_models()
    available = [str(m.get("id", "")) for m in listed]
    if names:
        wanted = [n.strip() for n in names.split(",") if n.strip()]
        if missing := [n for n in wanted if n not in available]:
            raise SystemExit(f"Not downloaded in {client.name}: {', '.join(missing)}")
        return wanted
    if isinstance(client, LemonadeClient):
        return [m for m in available if m.endswith("-NPU")]
    return [str(m["id"]) for m in listed if "tools" in (m.get("labels") or [])]


def load_results(paths: Sequence[Path]) -> list[TaskResult]:
    """Merge saved results; a later file replaces the same model, task and run.

    Tasks checked only by their reply are checked again with today's checker,
    so a fixed checker corrects old results without running the model again.
    A reply that may have been cut short keeps the verdict it was given (#98).
    """
    by_name = {t.name: t for t in TASKS}
    merged: dict[tuple[str, str, int], TaskResult] = {}
    for path in paths:
        for raw in json.loads(path.read_text())["results"]:
            result = TaskResult(**raw)
            task = by_name.get(result.task)
            whole = result.reply_whole or len(result.reply) < REPLY_KEEP
            again = not (result.error or result.read_source)  # (#135)
            if task and not task.checks_files and again and whole:
                reason = task.check(result.reply, Path())
                result.passed, result.reason = reason is None, reason or ""
            merged[(result.model, result.task, result.run)] = result
    return list(merged.values())


def main(argv: Sequence[str] | None = None) -> int:
    write_utf8()
    args = parse_args(argv)
    if args.report:
        saved = load_results(args.report)
        print(format_totals(saved) + "\n\n" + format_grid(saved))
        if failures := format_failures(saved):
            print("\n" + failures)
        elif any(r.tool_errors for r in saved):
            print("\n(These results predate per-call failure records.)")
        if reads := format_source_reads(saved):
            print("\n" + reads)
        return 0
    # --list shows every task there is, unless -t names some.
    tasks = list(TASKS) if args.list and not args.tasks else pick_tasks(args.tasks)
    if not extra_installed() and (skipped := [t.name for t in tasks if t.mcp]):
        print(f"Skipping {', '.join(skipped)}: {INSTALL_HINT}.", file=sys.stderr)
        tasks = [t for t in tasks if not t.mcp]
    if args.list:
        for task in tasks:
            only = "(only when named) " if task.only_named else ""
            print(f"{task.name:18} {task.skill:18} {only}{task.prompt}")
        return 0

    try:
        settings = Settings.from_env()
        if args.base_url:
            settings.base_url = normalize_base_url(args.base_url)
    except ValueError as exc:  # a bad HEARTH_ setting (#93)
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.backend:
        settings.backend = args.backend
    # Not HEARTH_CONTEXT_BUDGET (#137): the option, or else the server's
    # default, which connect() puts in; set before connecting, as the window
    # follows it.
    settings.context_budget = Settings().context_budget
    settings.context_budget_set = args.context_budget is not None
    if args.context_budget is not None:
        settings.context_budget = args.context_budget
    # Ollama's own 5 minutes: the benchmark loads and unloads models itself,
    # and shouldn't hold one in video memory for long after it ends (#110).
    settings.keep_alive = None
    try:
        client = connect(settings)
    except ServerError as exc:
        print(exc, file=sys.stderr)
        return 1
    context_budget = settings.context_budget
    # The server's, as connect() left it: tasks run as Hearth does there.
    replace_older_pages = settings.replace_older_pages

    out = args.out or Path("bench-results") / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    results: list[TaskResult] = []
    stopped = False
    with client:
        used = task_settings(
            "",
            args.max_steps,
            Path(),
            context_budget=context_budget,
            tool_output_chars=args.tool_output_chars,
            replace_older_pages=replace_older_pages,
            thinking=args.thinking,
        )
        record: dict[str, Any] = {
            "date": datetime.now().isoformat(timespec="seconds"),
            "machine": machine(),
            "commit": commit(),
            "backend": client.backend,
            "base_url": client.base_url,
            "server_version": server_version(client),
            "settings": {
                "context_window": context_window(used),
                "temperature": used.temperature,
                "max_tokens": used.max_tokens,
                "context_budget": used.context_budget,
                "tool_output_chars": used.tool_output_chars,
                "replace_older_pages": used.replace_older_pages,
                "thinking": used.thinking,
                "max_steps": used.max_steps,
            },
            "repeat": args.repeat,
            # Per model: load_seconds, and the window it was loaded with as the
            # server reports it, beside the one Hearth worked to (#97).
            "models": {},
        }

        def save() -> None:
            """Write what there is so far: a stopped run keeps its results (#96)."""
            record["stopped"] = stopped
            standard, named = by_set(results)
            record["summary"] = summarize(standard)
            if named:  # apart, as format_totals shows them
                record["summary_only_named"] = summarize(named)
            record["results"] = [asdict(r) for r in results]
            out.parent.mkdir(parents=True, exist_ok=True)
            partial = out.with_name(out.name + ".part")
            partial.write_text(json.dumps(record, indent=2))
            partial.replace(out)

        models = pick_models(client, args.models)
        print(f"{len(models)} model(s) × {len(tasks)} task(s) × {args.repeat} run(s)")
        try:
            for model in models:
                print(f"\n{model}")
                about: dict[str, Any] = {}
                record["models"][model] = about
                try:
                    about["load_seconds"] = warm_up(client, model, context_window(used))
                except ServerError as exc:
                    about["load_seconds"] = f"failed: {exc}"
                    print(f"  could not load: {exc}")
                    continue
                try:
                    about["window"] = client.loaded_window(model)
                except ServerError:
                    about["window"] = None  # only recorded: the tasks still run
                window = about["window"]
                print(
                    f"  loaded in {about['load_seconds']}s"
                    + (f" with a window of {window:,} tokens" if window else "")
                )
                if window and window < context_window(used):
                    print(
                        f"  note: Hearth works to {context_window(used):,} tokens, "
                        "so earlier tool results will be dropped sooner"
                    )
                context = context_length(client, model)
                about["context_tokens"] = context
                # Steps whose prompt_tokens are over it were cut by the server.
                about["prompt_limit"] = client.prompt_limit(model)
                if about["prompt_limit"]:
                    print(
                        f"  its server reads only the last {about['prompt_limit']:,} "
                        "tokens of a prompt (#380)"
                    )
                for task in tasks:
                    if task.images and cli.reads_images(client, model) is False:
                        about.setdefault("skipped", {})[task.name] = NO_IMAGES
                        print(f"  - {task.name:18} skipped: {NO_IMAGES}", flush=True)
                        if results:  # else the first result saves it
                            save()
                        continue
                    for run in range(1, args.repeat + 1):
                        result = run_task(
                            client, model, task, run=run, context_tokens=context,
                            max_steps=args.max_steps, verbose=args.verbose,
                            keep=args.keep, context_budget=context_budget,
                            tool_output_chars=args.tool_output_chars,
                            replace_older_pages=replace_older_pages,
                            thinking=args.thinking,
                        )  # fmt: skip
                        results.append(result)
                        save()
                        mark = "✓" if result.passed else "✗"
                        detail = "" if result.passed else f"  ({result.reason})"
                        if result.longer_replies:  # with more room (#125)
                            detail = f", {result.longer_replies} asked again" + detail
                        print(
                            f"  {mark} {task.name:18} {result.seconds:6.1f}s  "
                            f"{result.tool_calls} tools, {result.tool_errors} errors, "
                            f"{result.nudges} nudges{detail}",
                            flush=True,
                        )
        except KeyboardInterrupt:
            stopped = True
            print("\nStopped.")
            if results:
                save()

    if not results:
        return 130 if stopped else 1
    print("\n" + format_totals(results) + "\n\n" + format_grid(results))
    if failures := format_failures(results):
        print("\n" + failures)
    if reads := format_source_reads(results):
        print("\n" + reads)
    print(f"\nSaved {out}")
    return 130 if stopped else 0
