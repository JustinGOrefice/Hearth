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
    # ("bash:git push" for programs with subcommands).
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
        if words[0] in SUBCOMMAND_PROGRAMS and len(words) > 1:
            return f"bash:{words[0]} {words[1]}"
        return f"bash:{words[0]}"
