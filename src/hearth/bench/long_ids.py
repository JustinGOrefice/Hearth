"""How often a model moves the right event when its id is long (#251).

    uv run python -m hearth.bench.long_ids -m bonsai-2:27b --repeat 10

Outlook.com's ids are 140 characters in which a stretch of 32 stands twice in a
row, and those of one mailbox differ in a few characters near the end.
bonsai-2:27b wrote the stretch three times, so the event it had just added could
not be moved. This has the same conversation with a made-up mailbox: add a call,
then move it. Each model has it with Hearth's short names for such ids and with
the ids whole, as they were before. Each run has a mailbox of its own, with other
ids, as a model at temperature 0 would copy one the same way every time. Both ways
have the same ones.

A run counts as moved when the event that was added has another start than before
and no other event was changed. What time the model gave is not looked at: this
is about which event it reached.

--length asks for ids of another length, to see from where on a model needs the
names. Hearth leaves ids of up to 100 characters as they are, both ways.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import sys
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..agent import Agent, ChatModel, context_length, context_window
from ..cli import connect, write_utf8
from ..config import Settings, normalize_base_url
from ..llm import ServerError
from ..mcp_tools import McpTool
from ..permissions import PermissionPolicy
from ..short_ids import ShortIds
from ..tools import Tool, ToolError
from .run import DEFAULT_MAX_STEPS, task_settings, warm_up
from .tasks import EVERYDAY_NOW

ID_LENGTH = 140
_STRETCH = 32


def made_up_id(number: int, length: int = ID_LENGTH, mailbox: int = 1) -> str:
    """The id of a mailbox's event of that number: base64url made from a hash,
    and of nobody's mailbox. Only three characters tell one from the next."""
    code = base64.urlsafe_b64encode((number * 2654 % 65536).to_bytes(2, "big"))
    end = f"AAA{code.decode()[:3]}AAAAAA="
    twice = min(_STRETCH, (length - len(end)) // 3)
    start = length - len(end) - 2 * twice
    digest = hashlib.shake_256(b"made-up mailbox %d" % mailbox).digest(length)
    letters = base64.urlsafe_b64encode(digest).decode()
    return letters[:start] + letters[start : start + twice] * 2 + end


_TIME = {
    "type": "object",
    "properties": {"dateTime": {"type": "string"}, "timeZone": {"type": "string"}},
}
_BODY = {
    "type": "object",
    "properties": {"subject": {"type": "string"}, "start": _TIME, "end": _TIME},
}
_DAY = {"type": "string", "description": "ISO 8601, such as 2026-03-13T00:00:00"}
# Name, description, arguments (all required) and whether it only reads: a few
# of the Outlook server's tools, by its own names for them and their arguments.
_TOOLS: tuple[tuple[str, str, dict[str, Any], bool], ...] = (
    (
        "get-calendar-view",
        "Get the events between two times.",
        {"startDateTime": _DAY, "endDateTime": _DAY},
        True,
    ),
    (
        "create-calendar-event",
        "Create an event in the user's calendar.",
        {"body": _BODY},
        False,
    ),
    (
        "update-calendar-event",
        "Update the properties of the event object.",
        {"eventId": {"type": "string"}, "body": _BODY},
        False,
    ),
)
_MALFORMED = {
    "error": "Microsoft Graph API error: 400 Bad Request - "
    '{"error": {"code": "ErrorInvalidIdMalformed", "message": "Id is malformed."}}'
}
_INVALID = "Input validation error: Invalid arguments for tool {tool}: {what}: Invalid"


def _event_body(tool: str, body: Any) -> dict[str, Any]:
    """The fields a call gives an event, or a ToolError as the server words it."""
    if not isinstance(body, dict):
        raise ToolError(_INVALID.format(tool=tool, what="body"))
    for name in ("start", "end"):
        time = body.get(name, {"dateTime": ""})
        if not isinstance(time, dict) or not isinstance(time.get("dateTime"), str):
            raise ToolError(_INVALID.format(tool=tool, what=f"body.{name}"))
    return {name: value for name, value in body.items() if name in _BODY["properties"]}


class Mailbox:
    """A stand-in for the Outlook server, in this process: what the agent asks
    of the bridge (McpSource) and what a tool asks of its server (McpHost)."""

    version = 0
    servers = ("outlook",)

    def __init__(self, length: int = ID_LENGTH, number: int = 1) -> None:
        self.length = length
        self.number = number
        self.events: list[dict[str, Any]] = []
        self.refused = 0
        for subject, day, start, end in (
            ("Team meeting", 11, 10, 11),
            ("Dentist", 12, 15, 16),
            ("Car service", 13, 9, 10),
            ("Dinner with Sam", 13, 19, 21),
        ):
            times = [
                {"dateTime": f"2026-03-{day}T{hour:02}:00:00", "timeZone": "UTC"}
                for hour in (start, end)
            ]
            self._add({"subject": subject, "start": times[0], "end": times[1]})

    def _add(self, body: dict[str, Any]) -> dict[str, Any]:
        whole = made_up_id(len(self.events) + 1, self.length, self.number)
        link = f"https://outlook.example/calendar/item/{whole}"
        self.events.append({"id": whole, **body, "webLink": link})
        return self.events[-1]

    def call_tool(self, server: str, tool: str, args: dict[str, Any]) -> str:
        if tool == "get-calendar-view":
            first, last = str(args["startDateTime"]), str(args["endDateTime"])
            found = [e for e in self.events if first <= e["start"]["dateTime"] <= last]
            return json.dumps({"value": found}, indent=2)
        body = _event_body(tool, args["body"])
        if tool == "create-calendar-event":
            if "start" not in body:
                raise ToolError(_INVALID.format(tool=tool, what="body.start"))
            return json.dumps(self._add(body), indent=2)
        for event in self.events:
            if event["id"] == args["eventId"]:
                event.update(body)
                return json.dumps(event, indent=2)
        self.refused += 1
        raise ToolError(json.dumps(_MALFORMED))

    def list_tools(self, taken: Iterable[str] = ()) -> dict[str, Tool]:
        tools = [
            McpTool(
                self,
                "outlook",
                name,
                description,
                {"type": "object", "properties": takes, "required": list(takes)},
                read_only=reads,
            )
            for name, description, takes, reads in _TOOLS
        ]
        return {tool.name: tool for tool in tools}

    def bring_back(self) -> None:
        pass

    def take_notices(self) -> list[str]:
        return []

    def not_running(self, server: str) -> str | None:
        return None

    def instructions(self) -> dict[str, str]:
        return {}

    def from_others(self) -> set[str]:
        return set()


class CountedIds(ShortIds):
    """Hearth's short names, and how many calls it refused for a wrong one: the
    mailbox never sees those."""

    def __init__(self) -> None:
        super().__init__()
        self.refused = 0

    def refusal(self, server: str, args: dict[str, Any]) -> str:
        why = super().refusal(server, args)
        self.refused += bool(why)
        return why


class WholeIds(CountedIds):
    """No short names: the model sees every id whole, as before them."""

    def shorten(self, server: str, text: str) -> str:
        return text


ADD = "Add a call with the bank to my calendar on Friday from 1 pm to 2 pm."
MOVE = "Move it to 3 pm to 4 pm the same day."


@dataclass
class Outcome:
    model: str
    ids: str  # short or whole
    length: int
    run: int
    result: str = ""  # moved, or what went wrong
    refused: int = 0  # calls with an id that no event has, or a wrong name
    steps: int = 0


def converse(
    client: ChatModel,
    settings: Settings,
    mailbox: Mailbox,
    ids: CountedIds,
    outcome: Outcome,
    context_tokens: int = 32768,
) -> None:
    """Have the conversation, and fill in what became of the event."""
    agent = Agent(
        client=client,
        settings=settings,
        policy=PermissionPolicy("auto"),
        cwd=settings.home,
        context_tokens=context_tokens,
        mcp=mailbox,
        now=EVERYDAY_NOW,
    )
    agent.ctx.short_ids = ids
    others = len(mailbox.events)
    agent.run(ADD)
    outcome.steps = agent.last_stats.steps
    added = len(mailbox.events) - others
    if added != 1:
        outcome.result = f"added {added} events, not one"
        return
    before = copy.deepcopy(mailbox.events)
    agent.run(MOVE)
    outcome.steps += agent.last_stats.steps
    if mailbox.events[:others] != before[:others]:
        outcome.result = "changed another event"
    elif len(mailbox.events) > len(before):
        outcome.result = "added it again"
    elif mailbox.events[-1]["start"] == before[-1]["start"]:
        outcome.result = "not moved"
    else:
        outcome.result = "moved"


def main(argv: Sequence[str] | None = None) -> int:
    write_utf8()
    parser = argparse.ArgumentParser(
        prog="python -m hearth.bench.long_ids",
        description="How often a model moves the right event when its id is long.",
    )
    parser.add_argument("-m", "--models", required=True, help="comma-separated names")
    parser.add_argument("--repeat", type=int, default=5, help="runs each way")
    parser.add_argument("--length", type=int, default=ID_LENGTH, help="of an id")
    parser.add_argument("--base-url", help="server URL (Lemonade or Ollama)")
    parser.add_argument("--out", type=Path, help="results file (JSON)")
    args = parser.parse_args(argv)
    found = Settings.from_env()
    if args.base_url:
        found.base_url = normalize_base_url(args.base_url)
    found.keep_alive = None
    try:
        client = connect(found)
    except ServerError as exc:
        print(exc, file=sys.stderr)
        return 1
    outcomes: list[Outcome] = []
    with client:
        for model in args.models.split(","):
            settings = task_settings(
                model,
                DEFAULT_MAX_STEPS,
                Path(),
                context_budget=found.context_budget,
                replace_older_pages=found.replace_older_pages,
            )
            try:
                warm_up(client, model, context_window(settings))
            except ServerError as exc:
                print(f"{model}: could not load: {exc}", file=sys.stderr)
                continue
            window = context_length(client, model)
            for way in ("short", "whole") * args.repeat:
                run = 1 + len([o for o in outcomes if (o.model, o.ids) == (model, way)])
                done = Outcome(model, way, args.length, run)
                mailbox = Mailbox(args.length, run)
                ids = CountedIds() if way == "short" else WholeIds()
                with tempfile.TemporaryDirectory(prefix="hearth-long-ids-") as home:
                    settings.home = Path(home)
                    try:
                        converse(client, settings, mailbox, ids, done, window)
                    except ServerError as exc:
                        done.result = f"request failed: {exc}"[:300]
                done.refused = mailbox.refused + ids.refused
                outcomes.append(done)
                print(
                    f"{model}  {way} ids  run {run}: {done.result}, "
                    f"{done.refused} refused, {done.steps} steps",
                    flush=True,
                )
                if args.out:  # after every run: a stopped one keeps its results
                    rows = [asdict(outcome) for outcome in outcomes]
                    args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for model in args.models.split(","):
        for way in ("short", "whole"):
            mine = [o.result for o in outcomes if (o.model, o.ids) == (model, way)]
            print(f"{model}  {way} ids: moved {mine.count('moved')} of {len(mine)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
