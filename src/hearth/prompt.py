"""Builds the system prompt: who the assistant is, where it runs, what it knows."""

from __future__ import annotations

import platform
from datetime import datetime
from pathlib import Path

from .config import is_wsl

PROJECT_FILES = ("HEARTH.md", "AGENTS.md", "CLAUDE.md")
PROJECT_LIMIT = 4000
MEMORY_LIMIT = 3000

IDENTITY = """\
You are Hearth, a personal assistant for a software engineer. You run \
entirely on their own computer: a local model on an AMD Ryzen AI NPU, served \
by Lemonade. Nothing leaves the machine unless you use web_fetch.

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
it with remember.
- Be brief. Answer in plain text or simple Markdown. Say plainly when you do \
not know something or when a step failed."""


def build_system_prompt(
    cwd: Path,
    memory_path: Path,
    model: str,
    now: datetime | None = None,
    pythons: tuple[str, ...] | None = None,
) -> str:
    """pythons: the commands that run Python in bash (see tools.bash_pythons)."""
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
        f"- Model: {model}"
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
    sections = [IDENTITY.replace("{arithmetic}", arithmetic), environment]
    if project := read_project_instructions(cwd):
        name, text = project
        sections.append(f"Project instructions from {name}:\n{text}")
    if memory := read_limited(memory_path, MEMORY_LIMIT, keep_end=True):
        sections.append(f"What you remember about the user:\n{memory}")
    return "\n\n".join(sections)


def read_project_instructions(cwd: Path) -> tuple[str, str] | None:
    for name in PROJECT_FILES:
        if text := read_limited(cwd / name, PROJECT_LIMIT):
            return name, text
    return None


def read_limited(path: Path, limit: int, keep_end: bool = False) -> str:
    """Read a file, cut to limit characters (keeping the end for newest-last files)."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if len(text) <= limit:
        return text
    if keep_end:
        return "[... older entries omitted]\n" + text[-limit:].lstrip()
    return text[:limit].rstrip() + "\n[... truncated]"
