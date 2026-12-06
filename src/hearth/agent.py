"""The agent loop: ask the model, run the tools it calls, feed back results."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .config import Settings
from .llm import REPETITION, Completion, LemonadeClient, ToolCall
from .permissions import PermissionPolicy
from .prompt import build_system_prompt
from .tools import Tool, ToolContext, ToolError, default_tools, suggest_tool

CHARS_PER_TOKEN = 3.5
DROPPED_OUTPUT = "[older tool output removed to save context]"
MAX_NUDGES = 2
# When the current turn alone is too big, this many of its newest tool results
# are kept whole.
KEEP_RECENT_TOOL_RESULTS = 2
NUDGE = (
    "You described a next step but did not take it. Make the tool call now, "
    "or, if the task is finished, give the final answer."
)
LOOP_NUDGE = (
    "Your reply got stuck repeating itself and was cut off. Carry on with the "
    "task: make the next tool call, or give the final answer."
)
LOOP_NOTE = "(The reply was cut off because it kept repeating itself.)"
NUDGES = (NUDGE, LOOP_NUDGE)
# Small local models often end a reply by announcing a step ("Let me check
# the file.") without making the call. Such a reply is not a real answer.
_ANNOUNCED_STEP = re.compile(
    r"\b(let me(?! know)|let's|i'll|i will|i am going to|i'm going to|i need to|"
    r"next,? i|now i|i should|i can now)\b[^?]*$|"
    # "Need to rename the function definition itself in users.py"
    r"^((now|next|so),? )?(still )?need to\b[^?]*$|"
    # "Reading `api.py` again to confirm the exact content."
    r"^((now|next|then),? )?(reading|re-reading|checking|looking (at|for|into)|"
    r"searching|replacing|updating|editing|running|opening|examining|listing|"
    r"fetching|creating|writing|fixing|applying|verifying|inspecting|trying)\b"
    r"[^?\n]*$",
    re.IGNORECASE,
)
# A whole reply that only reports progress: "Found the port configuration!"
_PROGRESS_ONLY = re.compile(
    r"^(found|located|got) (it|them|the\b[^.!?\n]{0,60})[.!]*$", re.IGNORECASE
)
# A reply can also end on filler after the promise ("I'll list the files.
# Proceeding with the next step."). Such filler only makes sense mid-task.
_CONTINUATION = re.compile(
    r"^(now,? |ok(ay)?,? |so,? )?"
    r"((proceeding|moving on|continuing)( with\b| to\b| now\b|[.!]*$)|on to\b)|"
    r"\b(with|to|on to) the next step\b|"
    r"^(please )?(stand by|wait|hold on)\b|^one moment\b",
    re.IGNORECASE,
)


class ChatModel(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = ...,
        max_tokens: int = ...,
        temperature: float = ...,
        on_text: Any = ...,
        on_reasoning: Any = ...,
        repair_final_chunk: bool = ...,
    ) -> Completion: ...


class AgentUI:
    """Hooks for showing progress. The default shows nothing."""

    def text(self, chunk: str) -> None:
        """A piece of the model's visible reply, as it streams."""

    def reasoning(self, chunk: str) -> None:
        """A piece of a reasoning model's thinking."""

    def end_message(self) -> None:
        """The current streamed reply is complete."""

    def tool_start(self, tool: str, summary: str) -> None:
        """A tool is about to run."""

    def tool_end(self, tool: str, result: str, ok: bool) -> None:
        """A tool finished."""

    def tool_failed(self, call: ToolCall, kind: str, error: str) -> None:
        """A tool call failed, after tool_end. kind is one of FAILURE_KINDS."""

    def notice(self, text: str) -> None:
        """Something the user should know that the model did not say."""


REPEATED_FAILURE = (
    "You already made this exact call and it failed. Do not repeat it: change "
    "the arguments, use another tool, or tell the user what is blocking you."
)

# Why a tool call failed: no such tool, arguments that are not valid JSON,
# missing arguments, refused by the permission policy, the tool reported an
# error, or the tool crashed.
FAILURE_KINDS = ("unknown-tool", "bad-json", "bad-args", "denied", "tool-error",
                 "crash")  # fmt: skip


@dataclass
class TurnStats:
    steps: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    nudges: int = 0


@dataclass
class Agent:
    client: ChatModel
    settings: Settings
    policy: PermissionPolicy
    cwd: Path
    ui: AgentUI = field(default_factory=AgentUI)
    tools: dict[str, Tool] = field(default_factory=default_tools)
    context_tokens: int = 32768
    messages: list[dict[str, Any]] = field(default_factory=list)
    last_stats: TurnStats = field(default_factory=TurnStats)
    # Failed calls this turn, as name and arguments, to point out repeats.
    _failed_calls: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        self.ctx = ToolContext(
            cwd=self.cwd.resolve(),
            memory_path=self.settings.memory_path,
            output_limit=self.settings.tool_output_chars,
        )

    # -- public ----------------------------------------------------------------

    def reset(self) -> None:
        self.messages.clear()
        self.ctx.todos.clear()

    def run(self, user_text: str) -> str:
        """Handle one user message; returns the assistant's final reply."""
        self.messages.append({"role": "user", "content": user_text})
        stats = self.last_stats = TurnStats()
        self._failed_calls.clear()
        schemas = [tool.schema() for tool in self.tools.values()]
        nudges = 0
        try:
            for _ in range(self.settings.max_steps):
                stats.steps += 1
                completion = self._complete(schemas)
                stats.prompt_tokens += int(completion.usage.get("prompt_tokens", 0))
                stats.completion_tokens += int(
                    completion.usage.get("completion_tokens", 0)
                )
                self.messages.append(_assistant_message(completion))
                looped = completion.finish_reason == REPETITION
                if not completion.tool_calls:
                    if looped and nudges < MAX_NUDGES:
                        nudges += 1
                        stats.nudges += 1
                        self.messages.append({"role": "user", "content": LOOP_NUDGE})
                        continue
                    if looped:
                        self.ui.notice(LOOP_NOTE)
                        return f"{completion.content}\n\n{LOOP_NOTE}".strip()
                    if (
                        stats.tool_calls
                        and nudges < MAX_NUDGES
                        and announces_step(completion.content)
                    ):
                        nudges += 1
                        stats.nudges += 1
                        self.messages.append({"role": "user", "content": NUDGE})
                        continue
                    return completion.content
                for call in completion.tool_calls:
                    stats.tool_calls += 1
                    result = self._run_tool(call)
                    self.messages.append(
                        {"role": "tool", "tool_call_id": call.id, "content": result}
                    )
        except BaseException:
            self._repair_history()
            raise
        note = (
            f"(Stopped after {self.settings.max_steps} steps. Say 'continue' to let "
            "me keep going.)"
        )
        self.messages.append({"role": "assistant", "content": note})
        self.ui.notice(note)
        return note

    # -- internals -------------------------------------------------------------

    def _complete(self, schemas: list[dict[str, Any]]) -> Completion:
        system = build_system_prompt(
            self.ctx.cwd, self.settings.memory_path, self.settings.model
        )
        messages = self._fit_context(
            [{"role": "system", "content": system}, *self.messages]
        )
        try:
            return self.client.chat(
                messages,
                model=self.settings.model,
                tools=schemas,
                max_tokens=self.settings.max_tokens,
                temperature=self.settings.temperature,
                on_text=self.ui.text,
                on_reasoning=self.ui.reasoning,
                # Lemonade's NPU backend repeats the last token when streaming.
                repair_final_chunk=self.settings.model.endswith("-NPU"),
            )
        finally:
            self.ui.end_message()

    def _run_tool(self, call: ToolCall) -> str:
        tool = self.tools.get(call.name)
        if tool is None:
            guess = suggest_tool(call.name, self.tools)
            hint = f" Did you mean {guess}?" if guess else ""
            return self._fail(
                call,
                "unknown-tool",
                f"Error: there is no tool named {call.name!r}.{hint} Available: "
                + ", ".join(self.tools),
            )
        self.ui.tool_start(call.name, tool.summary(call.arguments))
        if call.parse_error:
            return self._fail(
                call,
                "bad-json",
                f"Error: {call.parse_error}. Call {call.name} again with valid JSON.",
            )
        try:
            tool.check_args(call.arguments)
        except ToolError as exc:
            return self._fail(call, "bad-args", f"Error: {exc}")
        try:
            decision = self.policy.check(tool, call.arguments)
            if not decision.allowed:
                return self._fail(call, "denied", decision.reason)
            result = tool.run(call.arguments, self.ctx)
        except ToolError as exc:
            return self._fail(call, "tool-error", f"Error: {exc}")
        except Exception as exc:  # noqa: BLE001 - any tool bug is the model's to hear
            return self._fail(call, "crash", f"Error: {type(exc).__name__}: {exc}")
        self.ui.tool_end(call.name, result, ok=True)
        return result

    def _fail(self, call: ToolCall, kind: str, result: str) -> str:
        key = call.name + " " + (call.raw_arguments or json.dumps(call.arguments,
                                                                   sort_keys=True))  # fmt: skip
        if key in self._failed_calls:
            result += f"\n{REPEATED_FAILURE}"
        self._failed_calls.add(key)
        self.ui.tool_end(call.name, result, ok=False)
        self.ui.tool_failed(call, kind, result)
        return result

    def _repair_history(self) -> None:
        """After an interruption, give every unanswered tool call a result.

        The chat API rejects a history where a tool call has no matching result.
        """
        answered = {m.get("tool_call_id") for m in self.messages if m["role"] == "tool"}
        for index in range(len(self.messages) - 1, -1, -1):
            message = self.messages[index]
            if message["role"] == "user":
                break
            if message["role"] != "assistant":
                continue
            missing = [
                {
                    "role": "tool",
                    "tool_call_id": c["id"],
                    "content": "Interrupted by the user.",
                }
                for c in message.get("tool_calls") or []
                if c["id"] not in answered
            ]
            if missing:
                self.messages[index + 1 : index + 1] = missing
                break

    def _fit_context(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Trim history to fit the model's context window.

        First old tool output is blanked, then the oldest whole turns are dropped.
        The system prompt and the latest turn are always kept.
        """
        # The margin covers the tool schemas (~1k tokens) and estimation error.
        budget = self.context_tokens - self.settings.max_tokens - 2048
        if estimate_tokens(messages) <= budget:
            return messages

        messages = [dict(m) for m in messages]
        turn_starts = [i for i, m in enumerate(messages) if is_turn_start(m)]
        last_turn = turn_starts[-1] if turn_starts else len(messages)
        if self._blank_tool_output(messages, messages[1:last_turn], budget):
            return messages

        system, rest = messages[0], messages[1:]
        while estimate_tokens([system, *rest]) > budget:
            later_turns = [i for i, m in enumerate(rest) if is_turn_start(m) and i > 0]
            if not later_turns:
                break
            rest = rest[later_turns[0] :]
        messages = [system, *rest]

        # Still too big: one long task filled the window. Blank the current
        # turn's older tool output, keeping the newest results.
        current = [m for m in rest if m["role"] == "tool"]
        self._blank_tool_output(
            messages, current[: max(len(current) - KEEP_RECENT_TOOL_RESULTS, 0)], budget
        )
        return messages

    @staticmethod
    def _blank_tool_output(
        messages: list[dict[str, Any]], candidates: list[dict[str, Any]], budget: int
    ) -> bool:
        """Blank tool results, oldest first, until messages fit; True if they do."""
        for message in candidates:
            if message["role"] == "tool" and message["content"] != DROPPED_OUTPUT:
                message["content"] = DROPPED_OUTPUT
                if estimate_tokens(messages) <= budget:
                    return True
        return estimate_tokens(messages) <= budget


def _assistant_message(completion: Completion) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": completion.content}
    if completion.tool_calls:
        message["tool_calls"] = [call.to_message() for call in completion.tool_calls]
    return message


def is_turn_start(message: dict[str, Any]) -> bool:
    """A message from the user, not a nudge the agent added itself."""
    return message["role"] == "user" and message.get("content") not in NUDGES


def announces_step(text: str) -> bool:
    """True when a reply ends by promising an action instead of finishing."""
    if _PROGRESS_ONLY.match(text.strip()):
        return True
    tail = text.strip()[-300:]
    if "?" in tail[-200:]:
        return False  # it is asking the user something, which ends a turn
    last_sentence = re.split(r"(?<=[.!])\s+(?=[A-Z])|\n\s*\n", tail)[-1].strip()
    return bool(
        _ANNOUNCED_STEP.search(last_sentence) or _CONTINUATION.search(last_sentence)
    )


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    chars = 0
    for message in messages:
        chars += len(str(message.get("content") or "")) + 16
        if calls := message.get("tool_calls"):
            chars += len(json.dumps(calls))
    return int(chars / CHARS_PER_TOKEN)


def context_length(client: LemonadeClient, model: str, default: int = 32768) -> int:
    """The model's context window as Lemonade reports it, or a default."""
    try:
        info = client.model_info(model)
    except Exception:  # noqa: BLE001 - any failure just means "unknown"
        return default
    value = info.get("context_length") or info.get("max_context_window")
    return int(value) if isinstance(value, int) and value > 0 else default
