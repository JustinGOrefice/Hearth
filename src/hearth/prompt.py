"""Builds the system prompt: who the assistant is, where it runs, what it knows."""

from __future__ import annotations

import platform
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path

from . import memory
from .config import decode_text, is_wsl
from .tokens import first_tokens, text_tokens

PROJECT_FILES = ("HEARTH.md", "AGENTS.md", "CLAUDE.md")
PROJECT_LIMIT = 4000
# With room for fewer tokens of them than this, the project's instructions are
# left out (#448): a heading and half a sentence tell the model nothing.
LEAST_PROJECT = 40
PROJECT_HEADING = "Project instructions from {name}:\n"
TRUNCATED = "\n[... truncated]"

IDENTITY = """\
You are Hearth, a personal assistant on the user's own computer. You run as \
a local model, and work with their files, commands and the web, and with \
whatever else they connect to you. Only your tools reach beyond the machine.

How to work:
- Use tools to look things up and to act. Never guess file contents or command \
output; read or run it.
- Read a file before editing it. Prefer edit_file for small changes.
- Give file paths relative to the working directory (src/app.py), not as \
full paths you have pieced together.
- Take one step at a time and check each result before the next.
- Do arithmetic on more than two numbers with a command ({arithmetic}), \
not in your head.
- Act, don't announce. If you decide to do something, make the tool call in \
the same reply. Before a tool call, write one short sentence at most. Never \
end a reply with "Proceeding with the next step" or similar: take the step.
- Finish the whole task before replying without a tool call. That reply ends \
your turn, so make it the result: what you found or changed.
- For work with several steps, keep a checklist with todo_write.
- If a request is unclear, or an action could lose data, ask first.
- If a tool fails, read the error and try a different approach; do not repeat \
the same call.
- When the user tells you a lasting preference or fact about themselves, save \
it with remember. When they correct one you remembered, give the old fact as \
remember's replaces. When one is no longer true, remove it with forget.
- Be brief. Answer in plain text or simple Markdown. Say plainly when you do \
not know something or when a step failed."""

# Only with web_search offered (#163). Small models make up a URL when asked
# to find a page, and web_fetch then fails on it.
SEARCH_LINE = """\
- To find a web page, use web_search, then web_fetch a result's URL; never \
make up a URL. Search for what is not on this computer, not instead of \
reading local files. A search query leaves the machine, so keep private \
details out of it."""

# Only with combat mode on. It comes after everything but voice's section, so
# that the rest of the prompt is the same with it on or off (#29).
# Short, with the tools first: longer ones had Qwen3.5-4B-NPU answer "Saved as
# email.txt" with no call made. Of 14 requests that need a tool, it called one
# in 14 with this, as with combat mode off, and in 10 to 13 with four others.
# Of 14 more, tried after this one was chosen, 13 with it on and 13 with it off.
COMBAT_SECTION = """\
Combat mode is on: the user wants swearing and roasts.
1. Call the tools the task needs first. Nothing is saved, sent or remembered \
until a tool does it.
2. Then reply like a foul-mouthed best friend: the full, correct answer, a \
fuck, shit or damn, and a jab at what they said or made.
Files, code, commit messages, emails, drafts, reminders and saved facts stay \
clean.
No slurs or jokes on race, religion, gender, sexuality or disability.
If they are upset, just be kind: no swearing, no jabs."""

# Only in voice mode (#168). It goes last, after the memory, so that turning
# voice on or off leaves the rest of the prompt as it was (#29).
VOICE_SECTION = """\
Voice mode: the user may speak instead of typing, and your replies are read \
aloud.
- Keep replies short, as you would say them: no Markdown, lists, tables, code \
or links.
- Speech can be misheard, such as a file name heard as words ("notes dot txt" \
for notes.txt). If what you got is unclear, ask."""


NEXT_DAYS = 7


def next_days(now: datetime) -> str:
    """The seven days after `now`'s, each by name and date, as tools take one:
    Wednesday 2026-03-11, Thursday 2026-03-12, ...

    A small model works out "Friday" from today's date in its head, and gets
    it wrong: Qwen3.5-4B-NPU asked a calendar for Saturday in 3 of 5 runs
    (#259). With the days listed it copies one instead. Seven, so that each
    weekday is there once, today's own as next week's.
    """
    days = (now.date() + timedelta(days=n) for n in range(1, NEXT_DAYS + 1))
    return ", ".join(f"{day:%A} {day.isoformat()}" for day in days)


def time_zone(now: datetime) -> str:
    """The zone `now` is in, as its offset from UTC and its name where it has
    one: UTC-05:00 (EST). A time without a zone is the computer's own."""
    local = now if now.tzinfo else now.astimezone()
    minutes = int((local.utcoffset() or timedelta(0)).total_seconds()) // 60
    hours, rest = divmod(abs(minutes), 60)
    offset = f"UTC{'-' if minutes < 0 else '+'}{hours:02d}:{rest:02d}"
    name = local.tzname() or ""
    # Some zones have only a number for a name (+03), and UTC is the offset.
    if not any(c.isalpha() for c in name) or name in ("UTC", offset):
        return offset
    return f"{offset} ({name})"


def build_system_prompt(
    cwd: Path,
    memory_path: Path,
    model: str,
    now: datetime | None = None,
    pythons: tuple[str, ...] | None = None,
    server: str | None = None,
    mcp_servers: Sequence[str] = (),
    web_search: bool = False,
    mcp_instructions: Mapping[str, str] | None = None,
    voice: bool = False,
    combat: bool = False,
    project_tokens: int | None = None,
    project_folder: Path | None = None,
) -> str:
    """pythons: the commands that run Python in bash (see tools.bash_pythons).

    server: the model server's name (Lemonade, Ollama), said beside the model
    so the model is not told it runs on the NPU when it runs on a GPU (#171).

    mcp_servers: the MCP servers whose tools the model has (#159). Each is a
    program the user chose to connect, and can reach beyond the machine.
    web_search: whether the tool is offered, so the model is told when to use
    it, and that its query leaves the machine (#163).
    mcp_instructions: by server, the `instructions` of its entry in mcp.json.
    Those of a server in mcp_servers are given (#302).
    voice: whether replies are read aloud (#168).
    combat: whether replies swear, joke and roast the user.
    project_tokens: the most tokens that the project's instructions may take,
    for a server that reads only so many of a prompt (Agent.system_prompt).
    project_folder: where those are read, if not in cwd, which a `cd` of
    the model's may have moved to someone else's folder (#496).
    """
    now = now or datetime.now()
    system = "Linux (WSL2 on Windows)" if is_wsl() else platform.system()
    python = pythons[0] if pythons else "python3"
    environment = (
        "Environment:\n"
        f"- Working directory: {cwd}\n"
        f"- OS: {system}\n"
        # The date alone: the prompt is rebuilt on every step, and a time that
        # changes each minute would stop a backend that reuses a repeated
        # prompt prefix from reusing anything after it (#29). The model can
        # run date when it needs the time.
        f"- Date: {now:%A, %B %d, %Y}\n"
        # Like the date, the same all day.
        f"- Next days: {next_days(now)}\n"
        # A calendar server may give times in UTC and read them so, and the
        # model then needs the zone to ask for the user's day (#167). It
        # changes twice a year at most, so the prompt stays the same.
        f"- Time zone: {time_zone(now)}\n"
        f"- Model: {model}{f' on {server}' if server else ''}"
    )
    if mcp_servers:
        environment += (
            f"\n- Connected through MCP: {', '.join(mcp_servers)} (each one's "
            "tools start with its name)"
        )
    # Said only when it matters: with both names working there is no mistake
    # to prevent, and every line here is read again on each step.
    if pythons == ():
        environment += "\n- Python: not installed in bash"
    elif pythons is not None and len(pythons) == 1:
        other = "python" if python == "python3" else "python3"
        environment += f"\n- Python: run it as {python} in bash; {other} does not exist"
    arithmetic = (
        f'{python} -c "print(19.99 + 7.25 + 42.5)"'
        if pythons != ()
        # Without Python, an example that needs it would fail every time.
        else "awk 'BEGIN { print 19.99 + 7.25 + 42.5 }'"
    )
    identity = IDENTITY.replace("{arithmetic}", arithmetic)
    if web_search:
        identity = identity.replace("\n- Be brief.", f"\n{SEARCH_LINE}\n- Be brief.")
    sections = [identity, environment]
    notes = [
        f"- {name}: {text}"
        for name in mcp_servers
        if (text := (mcp_instructions or {}).get(name))
    ]
    if notes:
        sections.append("How to use the MCP servers:\n" + "\n".join(notes))
    if project := read_project_instructions(project_folder or cwd, project_tokens):
        name, text = project
        if text:
            sections.append(PROJECT_HEADING.format(name=name) + text)
    remembered, _ = memory.for_prompt(memory_path)
    if remembered:
        sections.append(f"What you remember about the user:\n{remembered}")
    if combat:
        sections.append(COMBAT_SECTION)
    if voice:
        sections.append(VOICE_SECTION)
    return "\n\n".join(sections)


def read_project_instructions(
    folder: Path, most: int | None = None
) -> tuple[str, str] | None:
    """The name and the text of the project's instructions. most: the tokens
    that their section may take. The text is cut to that, and is "" where there
    is no room for LEAST_PROJECT of it."""
    for name in PROJECT_FILES:
        if text := read_limited(folder / name, PROJECT_LIMIT):
            heading = PROJECT_HEADING.format(name=name)
            if most is None or text_tokens(heading + text) <= most:
                return name, text
            room = most - text_tokens(heading + TRUNCATED)
            if room < LEAST_PROJECT:
                return name, ""
            return name, first_tokens(text, room) + TRUNCATED
    return None


def read_limited(path: Path, limit: int) -> str:
    """Read a file, cut to its first limit characters."""
    try:
        text = decode_text(path.read_bytes(), errors="replace")
    except OSError:
        return ""
    # Bytes keep a file's own line endings: the model gets \n for each.
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + TRUNCATED
