"""Decides whether a tool call may run.

Modes:
  ask       reads run freely; writes, commands and web access ask first (default)
  auto      everything runs without asking, except commands that are always blocked
  readonly  only reads run; everything else is refused
"""

from __future__ import annotations

import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .config import validate_mode
from .tools import Tool

Confirm = Callable[[Tool, dict[str, Any]], str]


@dataclass
class Decision:
    allowed: bool
    reason: str = ""


@dataclass
class PermissionPolicy:
    mode: str = "ask"
    confirm: Confirm | None = None
    # Keys the user answered "always" to: a tool name, or "bash:<program>".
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
        if self.mode == "auto" or kind == "memory":
            return Decision(True)
        key = self._key(tool, args)
        if key in self.always_allow:
            return Decision(True)
        if self.confirm is None:
            return Decision(False, "Refused: no way to ask the user for permission.")
        answer = self.confirm(tool, args).strip().lower()
        if answer in {"a", "always"}:
            self.always_allow.add(key)
            return Decision(True)
        if answer in {"y", "yes"}:
            return Decision(True)
        return Decision(
            False, "The user declined this action. Ask them how to proceed."
        )

    @staticmethod
    def _key(tool: Tool, args: dict[str, Any]) -> str:
        if tool.name != "bash":
            return tool.name
        try:
            words = shlex.split(str(args.get("command", "")))
        except ValueError:
            words = []
        # "always" for a bash command covers that program only, such as `git`.
        return f"bash:{words[0]}" if words else "bash:"
