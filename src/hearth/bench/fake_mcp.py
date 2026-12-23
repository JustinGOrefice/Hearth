"""A fake MCP server for benchmark tasks (#159). Needs the `mcp` extra to run.

A task gives it:
- its tools, as a recorded `tools/list` (name, description, inputSchema);
- canned results per call, matched on the tool and its arguments;
- a file to record the calls it gets in, which the task's check reads, and
  where the benchmark adds the calls Hearth refused (#339);
- for a calendar, its events, which one tool lists between two days (#167);
- for a house, its devices, which Home Assistant's tools read and change
  (#160).

Run as `python -m hearth.bench.fake_mcp SPEC.json CALLS.jsonl`, over stdio.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

# Where a task's folder keeps the calls: beside its files, as the check is
# given only that folder.
CALLS_FILE = ".mcp-calls.jsonl"


@dataclass(frozen=True)
class Canned:
    """The result of a call to `tool` whose arguments hold `args`.

    A string argument matches without regard to case or surrounding space,
    and a canned string that is part of the one given matches too ("dentist"
    in "dentist appointment"), as a model words a search its own way.
    """

    tool: str
    args: dict[str, Any]
    text: str
    is_error: bool = False

    def matches(self, tool: str, args: dict[str, Any]) -> bool:
        if tool != self.tool:
            return False
        return all(_same(want, args.get(key)) for key, want in self.args.items())


def _same(want: Any, given: Any) -> bool:
    if isinstance(want, str) and isinstance(given, str):
        return want.strip().lower() in given.strip().lower()
    return bool(want == given)


@dataclass(frozen=True)
class Event:
    """An event in a fake calendar, as text: 2026-03-11, 12:30, 13:30."""

    day: str
    start: str
    end: str
    title: str

    def line(self) -> str:
        on = date.fromisoformat(self.day)
        return f"{on:%a} {self.day}  {self.start}-{self.end}  {self.title}"


# -- a house (#160) --------------------------------------------------------------

# Home Assistant's tools that the fake house answers. Their names, what they
# answer and how they refuse are as Home Assistant 2026.12.2 gave them over
# its MCP server, with its demo devices (recorded 2026-12-10). Floors were not
# tried there, nor was a brightness of 0: what each does is written from its
# source.
TURN_ON, TURN_OFF = "intent__HassTurnOn", "intent__HassTurnOff"
LIGHT_SET = "light__HassLightSet"
SET_TEMPERATURE = "climate__HassClimateSetTemperature"
LIVE_CONTEXT = "homeassistant__GetLiveContext"
HOUSE_TOOLS = frozenset({TURN_ON, TURN_OFF, LIGHT_SET, SET_TEMPERATURE, LIVE_CONTEXT})

# What turning on and off does to each kind of device. The tools' own
# descriptions say it for a lock: on locks it, off unlocks it.
_TURNED = {
    TURN_ON: {"light": "on", "switch": "on", "lock": "locked", "cover": "open",
              "climate": "heat"},
    TURN_OFF: {"light": "off", "switch": "off", "lock": "unlocked",
               "cover": "closed", "climate": "off"},
}  # fmt: skip
# The arguments that say which devices a call is for, in the order a refusal
# repeats them, with how it words each.
_TARGETS = {
    "name": "name",
    "area": "area",
    "floor": "floor",
    "domain": "domains",
    "device_class": "device classes",
}
# The two a refusal repeats as bare words; a name, area or floor is in quotes.
_KINDS = {"domain", "device_class"}
# The kinds of device a tool is for, whatever the call says.
_ONLY = {LIGHT_SET: "light", SET_TEMPERATURE: "climate"}
# Words that YAML, which the house describes itself in, reads as something
# other than text: Home Assistant puts them in quotes.
_NOT_TEXT = {"on", "off", "yes", "no", "true", "false", "null", "~", ""}


@dataclass(frozen=True)
class Device:
    """A device in a fake house, as Home Assistant describes one."""

    name: str
    area: str
    domain: str  # light, switch, lock, cover, climate, sensor
    state: str
    floor: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.domain}.{_plain(self.name).replace(' ', '_')}"

    def context(self) -> str:
        lines = [
            f"- names: {self.name}",
            f"  domain: {self.domain}",
            f"  state: {_yaml(self.state)}",
        ]
        if self.area:
            lines.append(f"  areas: {self.area}")
        shown = dict(self.attributes)
        if self.domain == "light" and "brightness" in shown:
            # A light that is off has no brightness to give; one that is on
            # gives it both ways.
            if self.state == "on":
                shown["brightness_pct"] = round(shown["brightness"] * 100 / 255)
            else:
                shown["brightness"] = None
        if shown:
            lines.append("  attributes:")
            lines += [
                f"    {key}: {_yaml(value)}".rstrip() for key, value in shown.items()
            ]
        return "\n".join(lines)


def _yaml(value: Any) -> str:
    """A value as Home Assistant's overview writes it: numbers it keeps as
    text in quotes, as are words YAML would read as something else."""
    if value is None:
        return ""
    if isinstance(value, float):
        return str(value)
    text = str(value)
    numeric = text.replace(".", "", 1).lstrip("-").isdigit()
    if (
        numeric
        or text.lower() in _NOT_TEXT
        or not (text[0].isalnum() or text[0] == "°")
    ):
        return f"'{text}'"
    return text


def brightness_of(percent: float) -> int:
    """A brightness in percent as Home Assistant keeps it, from 0 to 255."""
    return round(percent * 255 / 100)


class Home:
    """The devices of a fake house while its server runs: a call that turns
    one off leaves it off for the calls after it."""

    def __init__(self, devices: Iterable[Device]) -> None:
        self.devices = list(devices)

    def answer(self, tool: str, args: dict[str, Any]) -> Canned:
        if tool == LIVE_CONTEXT:
            return self._overview(args)
        given = dict(args)
        if tool in _ONLY:
            given["domain"] = [_ONLY[tool]]
        try:
            found = self._targets(tool, given)
            changed = {i: self._changed(tool, self.devices[i], args) for i in found}
        except ValueError as exc:
            return Canned(tool, {}, f"Error calling tool: {exc}", is_error=True)
        done = {i: device for i, device in changed.items() if device is not None}
        if not done:
            ids = [self.devices[i].id for i in found]
            verb = "turn_on" if tool == TURN_ON else "turn_off"
            return Canned(
                tool, {}, f"Error calling tool: Failed to call {verb} for: {ids}",
                is_error=True,
            )  # fmt: skip
        for i, device in done.items():
            self.devices[i] = device
        success = [
            {"name": area, "type": "area", "id": _plain(area).replace(" ", "_")}
            for area in sorted(
                {d.area for d in done.values()} if args.get("area") else []
            )
        ]
        success += [
            {"name": device.name, "type": "entity", "id": device.id}
            for device in done.values()
        ]
        response = {
            "speech": {},
            "response_type": "action_done",
            "data": {"success": success, "failed": []},
        }
        return Canned(tool, {}, json.dumps(response))

    def _targets(self, tool: str, given: dict[str, Any]) -> list[int]:
        """The devices a call is for, or a ValueError worded as Home
        Assistant's refusal: the filter that leaves nothing is the one it
        names, and it applies them in this order."""
        asked = {key: _listed(given.get(key)) for key in _TARGETS}
        if not any(asked.values()):
            raise ValueError("Service handler cannot target all devices")
        said = ", ".join(
            f"{_TARGETS[key]} "
            + (", ".join(wanted) if key in _KINDS else repr(str(given[key])))
            for key, wanted in asked.items()
            if wanted
        )
        if tool == SET_TEMPERATURE:
            said += ", features 1"
        left = list(range(len(self.devices)))
        reasons = {
            "domain": "No entities matched the domain",
            "device_class": "No entities matched the device class",
            "name": "No entities matched the name",
            "floor": "No entities were on the floor",
            "area": "No entities were in the area",
        }
        for key, why in reasons.items():
            if not asked[key]:
                continue
            if key in {"floor", "area"} and asked[key][0] not in {
                _has(device, key) for device in self.devices
            }:
                raise ValueError(f"The {key} does not exist (given {said})")
            left = [i for i in left if _has(self.devices[i], key) in asked[key]]
            if not left:
                raise ValueError(f"{why} (given {said})")
        if tool == SET_TEMPERATURE and len(left) > 1:
            raise ValueError(
                "Multiple entities matched, but a single target is required "
                f"(given {said})"
            )
        return left

    def _overview(self, args: dict[str, Any]) -> Canned:
        """The devices and their states, all of them or those a name, a
        domain or an area picks."""
        left, why = list(self.devices), ""
        area, name = _plain(args.get("area") or ""), _plain(args.get("name") or "")
        domains = _listed(args.get("domain"))
        if area:
            if area not in {_plain(device.area) for device in left}:
                return _no_overview(f"Area '{args['area']}' does not exist")
            left = [d for d in left if _plain(d.area) == area]
            why = f"No exposed entities found in area '{args['area']}'"
        if domains and left:
            left = [d for d in left if d.domain in domains]
            why = why or (
                "No exposed entities found in domain(s): " + ", ".join(domains)
            )
        if name and left:
            # The whole name, or failing that every device whose name holds it.
            exact = [d for d in left if _plain(d.name) == name]
            left = exact or [d for d in left if name in _plain(d.name)]
            why = f"No exposed entities matched name '{args['name']}'"
        if not left:
            return _no_overview(why)
        overview = "".join(device.context() + "\n" for device in left)
        result = (
            "Live Context: An overview of the areas and the devices in this "
            f"smart home:\n{overview}"
        )
        return Canned(LIVE_CONTEXT, {}, json.dumps({"result": result}))

    def _changed(
        self, tool: str, device: Device, args: dict[str, Any]
    ) -> Device | None:
        """The device after the call, or None when the tool is not for its kind."""
        if tool in _TURNED:
            state = _TURNED[tool].get(device.domain)
            return replace(device, state=state) if state else None
        if tool == LIGHT_SET:
            if args.get("brightness") is None:
                return device
            percent = _number(args["brightness"], "HassLightSet", 0, 100)
            if not percent:
                # "0 is off", the tool says: Home Assistant turns the light
                # off and sets nothing, so it keeps the brightness it had.
                return replace(device, state="off")
            attributes = {**device.attributes, "brightness": brightness_of(percent)}
            return replace(device, state="on", attributes=attributes)
        degrees = _number(args.get("temperature"), "HassClimateSetTemperature",
                          -50, 150)  # fmt: skip
        return replace(device, attributes={**device.attributes, "temperature": degrees})


def _no_overview(why: str) -> Canned:
    return Canned(LIVE_CONTEXT, {}, json.dumps({"error": why}), is_error=True)


def _has(device: Device, key: str) -> str:
    if key == "device_class":
        return _plain(device.attributes.get("device_class", ""))
    return _plain(getattr(device, key))


def _listed(asked: Any) -> list[str]:
    """What a call asked for under one key, as plain words: names fit whole,
    without regard to case, as Home Assistant's do. "kitchen lights" is not a
    device because two lights are in the kitchen."""
    if not asked:
        return []
    return [_plain(one) for one in (asked if isinstance(asked, list) else [asked])]


def _plain(value: Any) -> str:
    return " ".join(str(value).lower().split())


def _number(value: Any, intent: str, low: float, high: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not low <= value <= high
    ):
        raise ValueError(f"Received invalid slot info for {intent}")
    return float(value)


def house_after(
    devices: Iterable[Device], calls: Iterable[dict[str, Any]]
) -> list[Device]:
    """The devices after the calls a server recorded, in the same order."""
    home = Home(devices)
    for call in calls:
        if call["tool"] in HOUSE_TOOLS:
            home.answer(call["tool"], call["arguments"])
    return home.devices


@dataclass(frozen=True)
class FakeServer:
    name: str
    tools: list[dict[str, Any]]
    results: list[Canned] = field(default_factory=list)
    # The result of a call nothing canned matches.
    default: str = "Nothing found."
    # A calendar (#167): `events_tool` lists the events from its `start` day
    # to its `end` day, both included. A range cannot be canned: a model may
    # ask for the one day, the week around it, or the day as a time.
    events_tool: str = ""
    events: list[Event] = field(default_factory=list)
    # A house (#160): Home Assistant's tools read and change these devices.
    devices: list[Device] = field(default_factory=list)
    # The tools its entry in mcp.json marks as only reading (`read_only`), as
    # a user's entry would: Hearth names them to a model whose calls to the
    # server keep failing (#212).
    read_only: list[str] = field(default_factory=list)
    # The tools its entry lists in `from_others`, as the wiki's mail entries
    # list the tool that reads one email (#258).
    from_others: list[str] = field(default_factory=list)
    # Its entry's `instructions`, as the wiki's entry for the server gives
    # them (#302).
    instructions: str = ""

    def answer(
        self, tool: str, args: dict[str, Any], home: Home | None = None
    ) -> Canned:
        """The result of a call. `home` is the house as the calls before this
        one left it; without it, the house is as the task set it up."""
        if tool not in {t["name"] for t in self.tools}:
            return Canned(tool, {}, f"Unknown tool: {tool}", is_error=True)
        if self.devices and tool in HOUSE_TOOLS:
            return (home or Home(self.devices)).answer(tool, args)
        if tool == self.events_tool:
            return self._events_between(tool, args)
        for canned in self.results:
            if canned.matches(tool, args):
                return canned
        return Canned(tool, {}, self.default)

    def _events_between(self, tool: str, args: dict[str, Any]) -> Canned:
        days = asked_days(args)
        if days is None:
            return Canned(
                tool,
                {},
                "start and end must be days written as YYYY-MM-DD, such as "
                "2026-03-11, with end not before start.",
                is_error=True,
            )
        start, end = days
        found = [e for e in self.events if start <= date.fromisoformat(e.day) <= end]
        if not found:
            return Canned(tool, {}, f"No events from {start} to {end}.")
        return Canned(tool, {}, "\n".join(event.line() for event in found))

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, text: str) -> FakeServer:
        data = json.loads(text)
        data["results"] = [Canned(**canned) for canned in data.get("results", [])]
        data["events"] = [Event(**event) for event in data.get("events", [])]
        data["devices"] = [Device(**device) for device in data.get("devices", [])]
        return cls(**data)

    def entry(self, spec: Path, calls: Path) -> dict[str, Any]:
        """Its entry in mcp.json."""
        entry: dict[str, Any] = {
            "command": sys.executable,
            "args": ["-m", "hearth.bench.fake_mcp", str(spec), str(calls)],
        }
        if self.read_only:
            entry["read_only"] = list(self.read_only)
        if self.from_others:
            entry["from_others"] = list(self.from_others)
        if self.instructions:
            entry["instructions"] = self.instructions
        return entry


def asked_days(args: dict[str, Any]) -> tuple[date, date] | None:
    """The first and last day a call for events asked for, or None when its
    `start` and `end` are not days in order. A time after the day is read as
    that day (2026-03-11T09:00), and `end` left out as the start day."""
    try:
        start = _day(args.get("start"))
        end = _day(args.get("end") or args.get("start"))
    except ValueError:
        return None
    return (start, end) if start <= end else None


def _day(value: Any) -> date:
    if not isinstance(value, str):
        raise ValueError("not a day")
    return date.fromisoformat(value.strip()[:10])


def read_calls(root: Path, refused: bool = False) -> list[dict[str, Any]]:
    """The calls a task's fake server got: {"tool": ..., "arguments": ...}.
    With refused, also those Hearth refused before the server got them,
    each with "refused" giving why (see bench.run.BenchPolicy)."""
    try:
        lines = (root / CALLS_FILE).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    calls = [json.loads(line) for line in lines if line.strip()]
    return [call for call in calls if refused or not call.get("refused")]


def record_call(
    path: Path, tool: str, arguments: dict[str, Any], refused: str = ""
) -> None:
    """refused: why Hearth refused the call, for one the server never got."""
    call: dict[str, Any] = {"tool": tool, "arguments": arguments}
    if refused:
        call["refused"] = refused
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(call) + "\n")


def serve(fake: FakeServer, calls: Path) -> None:
    import anyio
    import mcp_types as types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    async def list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=tool["name"],
                    description=tool.get("description"),
                    input_schema=tool.get("inputSchema", {"type": "object"}),
                )
                for tool in fake.tools
            ]
        )

    home = Home(fake.devices)

    async def call_tool(ctx: Any, params: Any) -> types.CallToolResult:
        arguments = dict(params.arguments or {})
        record_call(calls, params.name, arguments)
        canned = fake.answer(params.name, arguments, home)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=canned.text)],
            is_error=canned.is_error,
        )

    server = Server(fake.name, on_list_tools=list_tools, on_call_tool=call_tool)

    async def run() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(run)


def main(argv: list[str] | None = None) -> None:
    spec, calls = (argv if argv is not None else sys.argv[1:])[:2]
    serve(FakeServer.from_json(Path(spec).read_text(encoding="utf-8")), Path(calls))


if __name__ == "__main__":
    main()
