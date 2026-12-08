"""Decides whether a tool call may run.

Modes:
  ask       reads run freely; writes, commands, web access and saving to
            memory ask first (default)
  auto      everything runs without asking, except commands that are always blocked
  readonly  only reads run; everything else is refused
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .config import validate_mode
from .tools import Tool

Confirm = Callable[[Tool, dict[str, Any]], str]

# Programs whose first argument picks what they do (`git push` vs `git log`),
# so "always" covers the program and that subcommand only.
SUBCOMMAND_PROGRAMS = {
    "git", "gh", "uv", "uvx", "pip", "pip3", "npm", "npx", "pnpm", "yarn", "cargo",
    "go", "docker", "podman", "kubectl", "systemctl", "apt", "apt-get", "brew",
    "conda", "poetry", "make", "dotnet",
}  # fmt: skip
# Subcommands that run what is named after them (`uv run pytest`,
# `npm run build`, `docker run image`), so "always" covers that much only.
RUNNER_SUBCOMMANDS = {"run", "exec", "dlx"}
# Programs that only run the command given to them. "Always" for one of them
# would cover every command there is, so it covers nothing.
WRAPPER_PROGRAMS = {
    "sudo", "doas", "su", "env", "bash", "sh", "zsh", "dash", "ksh", "fish",
    "xargs", "nohup", "time", "timeout", "nice", "ionice", "watch", "exec", "eval",
    "command", "builtin", "ssh", "wsl", "cmd", "powershell", "pwsh",
}  # fmt: skip
# A command with any of these does more than run one program, so "always" for
# its program must not cover it.
_COMPOUND = re.compile(r"[;&|<>`\n\r]|\$\(")


@dataclass
class Decision:
    allowed: bool
    reason: str = ""


@dataclass
class PermissionPolicy:
    mode: str = "ask"
    confirm: Confirm | None = None
    # Keys the user answered "always" to: a tool name, or "bash:<program>"
    # ("bash:git push" for programs with subcommands, "bash:uv run pytest" for
    # a subcommand that runs a program).
    always_allow: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        validate_mode(self.mode)

    def set_mode(self, mode: str) -> None:
        self.mode = validate_mode(mode)

    def check(self, tool: Tool, args: dict[str, Any]) -> Decision:
        if reason := tool.blocked_reason(args):
            return Decision(False, f"Blocked: {reason}.")
        kind = tool.kind(args)
        if kind == "read":
            return Decision(True)
        if self.mode == "readonly":
            return Decision(False, "Refused: the assistant is in read-only mode.")
        if self.mode == "auto":
            return Decision(True)
        key = self._key(tool, args)
        if key is not None and key in self.always_allow:
            return Decision(True)
        if self.confirm is None:
            return Decision(False, "Refused: no way to ask the user for permission.")
        answer = self.confirm(tool, args).strip().lower()
        if answer in {"a", "always"}:
            if key is not None:
                self.always_allow.add(key)
            return Decision(True)
        if answer in {"y", "yes"}:
            return Decision(True)
        return Decision(
            False, "The user declined this action. Ask them how to proceed."
        )

    @staticmethod
    def _key(tool: Tool, args: dict[str, Any]) -> str | None:
        """What an "always" answer covers, or None if it can cover nothing more."""
        if tool.name != "bash":
            return tool.name
        command = str(args.get("command", ""))
        if _COMPOUND.search(command):
            return None
        try:
            words = shlex.split(command)
        except ValueError:
            return None
        if not words or "=" in words[0]:
            return None  # empty, or starts with VAR=value
        program = words[0]
        if program in WRAPPER_PROGRAMS:
            return None
        if program not in SUBCOMMAND_PROGRAMS:
            return f"bash:{program}"
        # The subcommand, and after one that runs a program (also one level
        # down, as in `uv tool run ruff`), that program. An option in their
        # place (`git -C dir push`, `uv run --with x y`) is neither, and what
        # follows it could be anything.
        named = 2
        for index in (1, 2):
            if words[index : index + 1] and words[index] in RUNNER_SUBCOMMANDS:
                named = index + 2
                break
        key = words[:named]
        if any(word.startswith("-") for word in key[1:]):
            return None
        return "bash:" + " ".join(key)
