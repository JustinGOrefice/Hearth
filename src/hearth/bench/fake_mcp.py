"""A fake MCP server for benchmark tasks (#159). Needs the `mcp` extra to run.

A task gives it:
- its tools, as a recorded `tools/list` (name, description, inputSchema);
- canned results per call, matched on the tool and its arguments;
- a file to record the calls it gets in, which the task's check reads;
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

# Home Assistant's tools that the fake house answers. Their names are those of
# Home Assistant's Assist API; what they answer is written from its docs and
# source, not recorded from a real instance.
TURN_ON, TURN_OFF = "HassTurnOn", "HassTurnOff"
LIGHT_SET = "HassLightSet"
SET_TEMPERATURE = "HassClimateSetTemperature"
LIVE_CONTEXT = "GetLiveContext"
HOUSE_TOOLS = frozenset({TURN_ON, TURN_OFF, LIGHT_SET, SET_TEMPERATURE, LIVE_CONTEXT})

# What turning on and off does to each kind of device. Home Assistant's prompt
# says it: "Use HassTurnOn to lock and HassTurnOff to unlock a lock."
_TURNED = {
    TURN_ON: {"light": "on", "switch": "on", "lock": "locked", "cover": "open"},
    TURN_OFF: {"light": "off", "switch": "off", "lock": "unlocked", "cover": "closed"},
}
# The arguments that say which devices a call is for.
_TARGETS = ("name", "area", "floor", "domain", "device_class")


@dataclass(frozen=True)
class Device:
    """A device in a fake house, as Home Assistant describes one."""

    name: str
    area: str
    domain: str  # light, switch, lock, cover, climate, sensor
    state: str
    floor: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)

    def context(self) -> str:
        lines = [
            f"- names: {self.name}",
            f"  domain: {self.domain}",
            f"  state: '{self.state}'",
            f"  areas: {self.area}",
        ]
        if self.attributes:
            lines.append("  attributes:")
            lines += [f"    {key}: '{value}'" for key, value in self.attributes.items()]
        return "\n".join(lines)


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
            overview = "\n".join(device.context() for device in self.devices)
            result = (
                "Live Context: An overview of the areas and the devices in this "
                f"smart home:\n{overview}"
            )
            return Canned(tool, {}, json.dumps({"success": True, "result": result}))
        if not any(args.get(key) for key in _TARGETS):
            return _refused(
                tool, "say which device: give a name, or an area and a domain"
            )
        found = [i for i, device in enumerate(self.devices) if _fits(device, args)]
        if not found:
            asked = ", ".join(
                f"{key} {args[key]!r}" for key in _TARGETS if args.get(key)
            )
            return _refused(tool, f"no device matches {asked}")
        try:
            changed = {i: self._changed(tool, self.devices[i], args) for i in found}
        except ValueError as exc:
            return _refused(tool, str(exc))
        done = {i: device for i, device in changed.items() if device is not None}
        if not done:
            names = ", ".join(self.devices[i].name for i in found)
            return _refused(tool, f"{tool} does not work on {names}")
        for i, device in done.items():
            self.devices[i] = device
        success = [
            {
                "name": device.name,
                "type": "entity",
                "id": f"{device.domain}.{device.name.lower().replace(' ', '_')}",
            }
            for device in done.values()
        ]
        response = {
            "speech": {},
            "response_type": "action_done",
            "data": {"targets": [], "success": success, "failed": []},
        }
        return Canned(tool, {}, json.dumps(response))

    def _changed(
        self, tool: str, device: Device, args: dict[str, Any]
    ) -> Device | None:
        """The device after the call, or None when the tool is not for its kind."""
        if tool in _TURNED:
            state = _TURNED[tool].get(device.domain)
            return replace(device, state=state) if state else None
        if tool == LIGHT_SET and device.domain == "light":
            percent = _number(args.get("brightness"), "brightness", 0, 100)
            attributes = {**device.attributes, "brightness": brightness_of(percent)}
            state = "on" if percent else "off"
            return replace(device, state=state, attributes=attributes)
        if tool == SET_TEMPERATURE and device.domain == "climate":
            degrees = _number(args.get("temperature"), "temperature", -50, 150)
            return replace(
                device, attributes={**device.attributes, "temperature": degrees}
            )
        return None


def _refused(tool: str, why: str) -> Canned:
    return Canned(tool, {}, f"Error calling {tool}: {why}.", is_error=True)


def _fits(device: Device, args: dict[str, Any]) -> bool:
    """Whether a call's name, area, floor, domain and device class all fit the
    device. Names fit whole, without regard to case, as Home Assistant's do:
    "kitchen lights" is not a device because two lights are in the kitchen."""
    has = {
        "name": device.name,
        "area": device.area,
        "floor": device.floor,
        "domain": device.domain,
        "device_class": str(device.attributes.get("device_class", "")),
    }
    for key in _TARGETS:
        asked = args.get(key)
        if not asked:
            continue
        wanted = asked if isinstance(asked, list) else [asked]
        if _plain(has[key]) not in {_plain(one) for one in wanted}:
            return False
    return True


def _plain(value: Any) -> str:
    return " ".join(str(value).lower().split())


def _number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number from {low} to {high}")
    if not low <= value <= high:
        raise ValueError(f"{name} must be from {low} to {high}")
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
        return {
            "command": sys.executable,
            "args": ["-m", "hearth.bench.fake_mcp", str(spec), str(calls)],
        }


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


def read_calls(root: Path) -> list[dict[str, Any]]:
    """The calls a task's fake server got: {"tool": ..., "arguments": ...}."""
    try:
        lines = (root / CALLS_FILE).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in lines if line.strip()]


def record_call(path: Path, tool: str, arguments: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"tool": tool, "arguments": arguments}) + "\n")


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
