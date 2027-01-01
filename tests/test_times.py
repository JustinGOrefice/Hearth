"""Tests for the dates and times that the question before a call shows in
words (#251)."""

import copy
import io
import json
import sys
import time
import tomllib
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

import pytest

from hearth import cli, reminders, times
from hearth.mcp_tools import McpTool
from hearth.tools import RemindTool, Tool, WriteFileTool

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    NEW_YORK: tzinfo | None = ZoneInfo("America/New_York")
except (ImportError, ZoneInfoNotFoundError):  # Windows without tzdata
    NEW_YORK = None

needs_zones = pytest.mark.skipif(NEW_YORK is None, reason="no time zone data")

# New York's clock in December, and India's all year, with no zone data needed.
EST = timezone(timedelta(hours=-5), "EST")
INDIA = timezone(timedelta(hours=5, minutes=30), "IST")

DAY = "Friday, December 25, 2026"
HERE = "  On this computer's clock: "
UNREAD = "  Hearth cannot read that time zone, so it cannot say what time this is here."
END_FIRST = "  The end is before the start."
NO_LENGTH = "  The start and the end are the same time."
LAST_DAY = "  In Google and Outlook the last day is the one before: "
# The call from #251: a call was asked for "from 1:30pm to 2:30pm".
CALL = {
    "summary": "Call",
    "startTime": "2026-12-25T13:00:00",
    "endTime": "2026-12-25T14:00:00",
}


class Host:
    """No server: these tools are only asked about."""

    def call_tool(self, server: str, tool: str, args: dict[str, Any]) -> str:
        raise AssertionError("the call was not allowed")


@pytest.fixture(autouse=True)
def in_new_york(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reminders, "zone", lambda: EST)
    monkeypatch.setattr("builtins.input", lambda text: "n")


def question(args: dict[str, Any], tool: Tool | None = None) -> str:
    """What the terminal shows before a call, up to the answers."""
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    ui.confirm(
        tool or McpTool(Host(), "calendar", "create_event", "", {}, always_ask=True),
        args,
    )
    return str(ui.out.getvalue())  # type: ignore[attr-defined]


def told(args: dict[str, Any], tool: Tool | None = None) -> list[str]:
    """The lines between the question and the arguments, which are to show
    below as they always have."""
    given = copy.deepcopy(args)
    out = question(args, tool)
    assert args == given
    arguments = f"  {cli._describe_args(args)}\n"
    assert out.endswith(arguments)
    return [line[2:] for line in out.removesuffix(arguments).splitlines()[2:]]


def event(start: str, end: str, **more: Any) -> dict[str, Any]:
    """Google's create_event."""
    return {"summary": "Call", "startTime": start, "endTime": end, **more}


def outlook(start: str, end: str, zone: str | None, **more: Any) -> dict[str, Any]:
    """create-calendar-event of ms-365-mcp-server: the event is in the body,
    and each time is an object with its zone."""
    return {
        "body": {
            "subject": "Call",
            "start": {"dateTime": start, "timeZone": zone},
            "end": {"dateTime": end, "timeZone": zone},
            **more,
        }
    }


def test_the_call_from_251_shows_its_times_in_words() -> None:
    assert question(CALL) == (
        "\nAllow calendar_create_event (create_event, from the MCP server calendar)?\n"
        "  Friday, December 25, 2026, 1:00 PM to 2:00 PM\n"
        "  {\n"
        '    "summary": "Call",\n'
        '    "startTime": "2026-12-25T13:00:00",\n'
        '    "endTime": "2026-12-25T14:00:00"\n'
        "  }\n"
    )


@pytest.mark.parametrize(
    ("args", "lines"),
    [
        # The computer's own zone needs no second line; any other one does.
        (event("2026-12-25T13:30:00-05:00", "2026-12-25T14:30:00-05:00"),
         [f"{DAY}, 1:30 PM to 2:30 PM (UTC-05:00)"]),
        (event("2026-12-25T18:30:00Z", "2026-12-25T19:30:00Z"),
         [f"{DAY}, 6:30 PM to 7:30 PM (UTC)", f"{HERE}{DAY}, 1:30 PM to 2:30 PM"]),
        (event("2026-12-25T18:30:00", "2026-12-25T19:30:00", timeZone="utc"),
         [f"{DAY}, 6:30 PM to 7:30 PM (UTC)", f"{HERE}{DAY}, 1:30 PM to 2:30 PM"]),
        # An end on another day, on this clock or only on the other one.
        (event("2026-12-25T22:00:00", "2026-12-26T00:15:00"),
         [f"{DAY}, 10:00 PM to Saturday, December 26, 2026, 12:15 AM"]),
        (event("2026-12-26T02:00:00+00:00", "2026-12-26T06:00:00+00:00"),
         ["Saturday, December 26, 2026, 2:00 AM to 6:00 AM (UTC)",
          f"{HERE}{DAY}, 9:00 PM to Saturday, December 26, 2026, 1:00 AM"]),
        # update_event with a start keeps the event's length.
        ({"eventId": "abc", "startTime": "2026-12-25T12:00:00"},
         [f"startTime: {DAY}, 12:00 PM"]),
        # Microsoft's shape, with its seven digits, and with other capitals.
        (outlook("2026-12-25T18:30:00.0000000", "2026-12-25T19:30:00.0000000", "UTC"),
         [f"{DAY}, 6:30 PM to 7:30 PM (UTC)", f"{HERE}{DAY}, 1:30 PM to 2:30 PM"]),
        (outlook("2026-12-25T13:30:00", "2026-12-25T14:30:00", None),
         [f"{DAY}, 1:30 PM to 2:30 PM"]),
        ({"body": {"Event": {"Start": {"DateTime": "2026-12-25T18:30", "TimeZone": "UTC"},
                             "End": {"DateTime": "2026-12-25T19:30", "TimeZone": "UTC"}}}},
         [f"{DAY}, 6:30 PM to 7:30 PM (UTC)", f"{HERE}{DAY}, 1:30 PM to 2:30 PM"]),
        # The zone of what the times are in, and a zone for each.
        ({"timeZone": "UTC", "event": {"start": "2026-12-25T18:30:00"}},
         [f"event.start: {DAY}, 6:30 PM (UTC)", f"{HERE}{DAY}, 1:30 PM"]),
        ({"startDateTime": "2026-12-25T18:30:00", "startTimeZone": "UTC",
          "endDateTime": "2026-12-25T14:30:00-05:00"},
         [f"{DAY}, 6:30 PM (UTC) to {DAY}, 2:30 PM (UTC-05:00)",
          f"{HERE}{DAY}, 1:30 PM to 2:30 PM"]),
        # Seconds only when there are any, and a space for the T.
        ({"begin_at": "2026-12-25 09:00", "end_at": "2026-12-25 23:59:59"},
         [f"{DAY}, 9:00 AM to 11:59:59 PM"]),
    ],
)  # fmt: skip
def test_times_are_told_in_words(args: dict[str, Any], lines: list[str]) -> None:
    assert told(args) == lines


@pytest.mark.parametrize(
    ("args", "lines"),
    [
        (event("2026-12-25", "2026-12-25"), [DAY]),
        ({"dueDate": "2026-12-25"}, [f"dueDate: {DAY}"]),
        ({"startDate": "2026-12-25", "endDate": "2026-12-27"},
         [f"{DAY} to Sunday, December 27, 2026"]),
        # Both services take the day after the last as the end. In Google's API
        # a date in place of a dateTime is what makes an event all day.
        ({"start": {"date": "2026-12-25"}, "end": {"date": "2026-12-27"}},
         [f"{DAY} to Sunday, December 27, 2026 (all day)",
          f"{LAST_DAY}Saturday, December 26, 2026."]),
        ({"due": {"date": "2026-12-25"}}, [f"due: {DAY}"]),
        (event("2026-12-25", "2026-12-26", allDay=True),
         [f"{DAY} to Saturday, December 26, 2026 (all day)",
          f"{LAST_DAY}{DAY}."]),
        # A whole day is the same day in every zone: no time here.
        (outlook("2026-12-25T00:00:00", "2026-12-28T00:00:00", "UTC", isAllDay=True),
         [f"{DAY} to Monday, December 28, 2026 (all day)",
          f"{LAST_DAY}Sunday, December 27, 2026."]),
        (event("2026-12-25", "2026-12-24", allDay=True),
         [f"{DAY} to Thursday, December 24, 2026 (all day)", END_FIRST]),
        # Not whole days, whatever the call says.
        (event("2026-12-25T09:00:00", "2026-12-25T17:00:00", allDay=True),
         [f"{DAY}, 9:00 AM to 5:00 PM", "  The call also says that this is all day."]),
        (event("2026-12-25T00:00:00", "2026-12-26T00:00:00", allDay=False),
         [f"{DAY}, 12:00 AM to Saturday, December 26, 2026, 12:00 AM"]),
    ],
)  # fmt: skip
def test_whole_days(args: dict[str, Any], lines: list[str]) -> None:
    assert told(args) == lines


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("2026-12-25T14:00:00", "2026-12-25T13:00:00"),
        ("2026-12-25", "2026-12-24"),
        ("2026-12-25T13:00:00-05:00", "2026-12-25T17:30:00Z"),  # 12:30 PM
    ],
)
def test_an_end_before_its_start_is_pointed_out(start: str, end: str) -> None:
    assert told(event(start, end))[-1] == END_FIRST


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("2026-12-25T13:00:00", "2026-12-25T13:00:00"),
        ("2026-12-25T18:00:00Z", "2026-12-25T14:00:00-05:00"),  # an hour later
    ],
)
def test_an_end_that_is_not_before_its_start_is_not(start: str, end: str) -> None:
    assert END_FIRST not in told(event(start, end))


def test_a_start_and_an_end_at_the_same_time_are_pointed_out() -> None:
    # Asked to move an hour-long event, bonsai-2:27b sent the new start as the
    # end too (#251).
    at = "2026-12-25T18:30:00"
    assert told(outlook(at, at, "UTC")) == [
        f"{DAY}, 6:30 PM to 6:30 PM (UTC)",
        f"{HERE}{DAY}, 1:30 PM to 1:30 PM",
        NO_LENGTH,
    ]


@pytest.mark.parametrize(
    ("start", "end", "zone", "same"),
    [
        ("2026-12-25T13:00:00", "2026-12-25T13:00", "", True),
        # Midnight, where the call does not say that the event is all day.
        ("2026-12-25T00:00:00", "2026-12-25T00:00:00", "", True),
        # A zone Hearth cannot read is still one zone.
        ("2026-12-25T13:00:00", "2026-12-25T13:00:00", "Mars", True),
        # One moment in two zones, here on two days, and one clock time in two.
        ("2026-12-26T01:00:00Z", "2026-12-25T20:00:00-05:00", "", True),
        ("2026-12-25T13:00:00Z", "2026-12-25T13:00:00-05:00", "", False),
        # The hour that New York's clock shows twice when it goes back.
        ("2026-11-01T01:30:00-04:00", "2026-11-01T01:30:00-05:00", "", False),
        ("2026-12-25T13:00:00", "2026-12-25T13:00:01", "", False),
        ("2026-12-25T13:00:00", "2026-12-26T13:00:00", "", False),
        # One day. Then a day and a time, where what is meant is not known.
        ("2026-12-25", "2026-12-25", "", False),
        ("2026-12-25", "2026-12-25T00:00:00", "", False),
        # No time on the clock in UTC, so not known.
        ("0001-01-01T00:00:00+05:00", "0001-01-01T01:00:00+05:00", "", False),
    ],
)
def test_the_same_time_is_the_same_moment(
    start: str, end: str, zone: str, same: bool
) -> None:
    assert (NO_LENGTH in told(event(start, end, timeZone=zone))) is same


@pytest.mark.parametrize(
    "args",
    [
        {"start": {"date": "2026-12-25"}, "end": {"date": "2026-12-25"}},
        event("2026-12-25", "2026-12-25", allDay=True),
        outlook("2026-12-25T00:00:00", "2026-12-25T00:00:00", "UTC", isAllDay=True),
        # Google's server takes any time in an all-day event as midnight.
        event("2026-12-25T09:00:00", "2026-12-25T09:00:00", allDay=True),
    ],
)
def test_an_all_day_event_on_one_day_is_not_pointed_out(args: dict[str, Any]) -> None:
    assert NO_LENGTH not in told(args)


@needs_zones
def test_a_named_zone_is_shown_with_the_time_here(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reminders, "zone", lambda: NEW_YORK)
    winter = ("2026-12-25T13:30:00", "2026-12-25T14:30:00")
    assert told(event(*winter, timeZone="America/New_York")) == [
        f"{DAY}, 1:30 PM to 2:30 PM (America/New_York)"
    ]
    # Another name for the same clock.
    assert told(event(*winter, timeZone="America/Toronto")) == [
        f"{DAY}, 1:30 PM to 2:30 PM (America/Toronto)"
    ]
    assert told(outlook(*winter, "America/Los_Angeles")) == [
        f"{DAY}, 1:30 PM to 2:30 PM (America/Los_Angeles)",
        f"{HERE}{DAY}, 4:30 PM to 5:30 PM",
    ]
    # Four hours from UTC in July, not five.
    assert told({"at": "2026-07-03T17:30:00Z"}) == [
        "at: Friday, July 3, 2026, 5:30 PM (UTC)",
        f"{HERE}Friday, July 3, 2026, 1:30 PM",
    ]


@needs_zones
def test_a_zone_beside_a_time_with_another_offset_is_pointed_out() -> None:
    # Which of the two counts is the server's to say.
    args = event("2026-12-25T13:30:00Z", "2026-12-25T14:30:00Z")
    assert told({**args, "timeZone": "America/New_York"}) == [
        f"{DAY}, 1:30 PM to 2:30 PM (UTC)",
        f"{HERE}{DAY}, 8:30 AM to 9:30 AM",
        "  The call also names a time zone that differs: America/New_York.",
    ]
    args = event("2026-12-25T13:30:00-05:00", "2026-12-25T14:30:00-05:00")
    assert told({**args, "timeZone": "America/New_York"}) == [
        f"{DAY}, 1:30 PM to 2:30 PM (UTC-05:00)"
    ]


@needs_zones
def test_a_start_and_an_end_in_two_named_zones_are_compared() -> None:
    given = {"startTimeZone": "America/New_York", "endTimeZone": "America/Los_Angeles",
             "startTime": "2026-12-25T13:00:00"}  # fmt: skip
    for end, last in (("10:00", NO_LENGTH), ("09:30", END_FIRST)):
        assert told({**given, "endTime": f"2026-12-25T{end}:00"})[-1] == last
    assert told({**given, "endTime": "2026-12-25T11:00:00"}) == [
        f"{DAY}, 1:00 PM (America/New_York) to {DAY}, 11:00 AM (America/Los_Angeles)",
        f"{HERE}{DAY}, 1:00 PM to 2:00 PM",
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows needs tzdata")
def test_named_zones_can_be_read_on_windows() -> None:
    # Without tzdata the tests that need zones are skipped, and none fails (#403).
    assert NEW_YORK is not None


@pytest.mark.parametrize(
    ("system", "added"), [("win32", True), ("linux", False), ("darwin", False)]
)
def test_the_mcp_extra_has_the_zones_for_windows(system: str, added: bool) -> None:
    requirements = pytest.importorskip("packaging.requirements")
    project = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )
    extra = project["project"]["optional-dependencies"]["mcp"]
    installed = {
        needed.name
        for needed in map(requirements.Requirement, extra)
        if needed.marker is None or needed.marker.evaluate({"sys_platform": system})
    }
    assert ("tzdata" in installed) is added
    assert {"mcp", "keyring"} <= installed


def test_without_zone_data_only_utc_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    # Hearth on Windows, installed before the extra had tzdata (#403).
    def no_data(name: str) -> tzinfo:
        raise ZoneInfoNotFoundError(f"No time zone found with key {name}")

    monkeypatch.setattr(times, "ZoneInfo", no_data)
    at = ("2026-12-25T13:00:00", "2026-12-25T14:00:00")
    assert told(event(*at, timeZone="America/New_York")) == [
        f'{DAY}, 1:00 PM to 2:00 PM (time zone "America/New_York")',
        UNREAD,
    ]
    assert told(event(*at, timeZone="UTC"))[0] == f"{DAY}, 1:00 PM to 2:00 PM (UTC)"


def test_a_zone_hearth_cannot_read_beside_an_offset_is_pointed_out() -> None:
    # Microsoft's schema has a Windows name as its example. The server may go by
    # it all the same.
    given = outlook(
        "2026-12-25T13:30:00Z", "2026-12-25T14:30:00Z", "Eastern Standard Time"
    )
    also = "  The call also names a time zone Hearth cannot read: "
    assert told(given) == [
        f"{DAY}, 1:30 PM to 2:30 PM (UTC)",
        f"{HERE}{DAY}, 8:30 AM to 9:30 AM",
        f'{also}"Eastern Standard Time".',
    ]
    # Each of two, and none of the model's text as a line of its own.
    given["body"]["end"]["timeZone"] = "X\n  Friday"
    assert told(given)[2:] == [
        f'{also}"Eastern Standard Time".',
        f'{also}"X\\n  Friday".',
    ]


def test_each_time_has_its_own_zone() -> None:
    at = "2026-12-25T18:30:00"
    args = {"start1": at, "start1TimeZone": "UTC", "start2": at,
            "start2TimeZone": "Mars", "start_10": at, "restartTime": at}  # fmt: skip
    assert told(args) == [
        f"start1: {DAY}, 6:30 PM (UTC)",
        f"{HERE}{DAY}, 1:30 PM",
        f'start2: {DAY}, 6:30 PM (time zone "Mars")',
        UNREAD,
        f"start_10: {DAY}, 6:30 PM",
        f"restartTime: {DAY}, 6:30 PM",
    ]


def test_the_time_here_in_another_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reminders, "zone", lambda: INDIA)
    assert told(event("2026-12-25T18:30:00Z", "2026-12-25T19:30:00Z")) == [
        f"{DAY}, 6:30 PM to 7:30 PM (UTC)",
        f"{HERE}Saturday, December 26, 2026, 12:00 AM to 1:00 AM",
    ]
    assert told({"at": "2026-12-25T09:00:00+0530"}) == [
        f"at: {DAY}, 9:00 AM (UTC+05:30)"
    ]


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="Windows has no tzset")
def test_the_time_here_is_on_the_system_s_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reminders, "zone", lambda: None)
    monkeypatch.setenv("TZ", "EST5EDT,M3.2.0,M11.1.0")
    time.tzset()
    try:
        assert told({"at": "2026-12-25T18:30:00Z"})[1] == f"{HERE}{DAY}, 1:30 PM"
        assert told({"at": "2026-07-03T17:30:00Z"})[1].endswith("2026, 1:30 PM")
    finally:
        monkeypatch.undo()
        time.tzset()


@pytest.mark.parametrize(
    ("zone", "shown"),
    [
        ("Eastern Standard Time", '"Eastern Standard Time"'),  # Windows' name
        ("../../etc/passwd", '"../../etc/passwd"'),
        # The model's text, which must not make a line of its own.
        (
            "X)\n  On this computer's clock: noon",
            '"X)\\n  On this computer\'s clock: noon"',
        ),
        ("\u202e\x1b[2J", '"\\u202e\\u001b[2J"'),
        ("z" * 500, '"' + "z" * 60 + '..."'),
    ],
)
def test_a_zone_hearth_cannot_read_is_shown_as_given(zone: str, shown: str) -> None:
    given = outlook("2026-12-25T13:00:00", "2026-12-25T14:00:00", zone)
    assert told(given) == [f"{DAY}, 1:00 PM to 2:00 PM (time zone {shown})", UNREAD]


@pytest.mark.parametrize(
    "text",
    [
        "2026-02-30",
        "2026-02-30T13:00:00",
        "2026-12-25T25:00:00",
        "2026-12-25T24:00:00",
        "2026-12-25T13:60:00",
        "2026-13-25",
        "0000-12-25",
        "2026-12-25T13:00:00+25:00",
        "2026-12-25T13:00:00+05:75",
        "2026-12",
        "20261225",
        "2026-12-25-notes",
        "13:00",
        "\u0662\u0660\u0662\u0666-12-25",  # 2026 in Arabic digits
        "Call on 2026-12-25",
        "2026-12-25T13:00:00\n2026-12-26T13:00:00",
        "",
    ],
)
def test_what_is_not_a_time_is_left_in_the_arguments(text: str) -> None:
    assert times.read_time(text) is None
    assert told({"summary": "Call", "startTime": text}) == []


@pytest.mark.parametrize("text", ["0001-01-01T00:00:00Z", "9999-12-31T23:59:59Z"])
def test_a_time_the_clock_here_cannot_show(
    text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The year before 1, or after 9999, on one of these two clocks.
    for zone in (EST, INDIA):
        monkeypatch.setattr(reminders, "zone", lambda zone=zone: zone)
        assert told({"at": text})[0].endswith(" (UTC)")


def test_text_that_holds_a_date_makes_no_lines() -> None:
    body = "2026-12-25T13:00:00 is when we meet.\n" + "Bring the plans. " * 40
    assert told({"title": "Plans", "body": body}) == []
    # JSON text is looked into only where the tool does not take it as text:
    # a note or a file can hold JSON with dates in it.
    note = json.dumps({"start": "2026-12-25", "end": "2026-12-26"})
    assert told({"path": "a.json", "content": note}, WriteFileTool()) == []
    text = {"type": "string"}
    for schema in (
        text,
        {"type": ["string", "null"]},
        {"anyOf": [text, {"type": "null"}]},  # str | None in a Python server
        {"oneOf": [{"type": "null"}, text]},
    ):
        takes = {"type": "object", "properties": {"content": schema}}
        tool = McpTool(Host(), "notes", "write", "", takes)
        assert told({"content": note}, tool) == []


def test_an_event_sent_as_json_text_shows_its_times() -> None:
    body = outlook("2026-12-25T18:30:00", "2026-12-25T19:30:00", "UTC")["body"]
    assert told({"body": json.dumps(body)}) == [
        f"{DAY}, 6:30 PM to 7:30 PM (UTC)",
        f"{HERE}{DAY}, 1:30 PM to 2:30 PM",
    ]
    schema = {"anyOf": [{"type": "object"}, {"type": "null"}]}
    takes = {"type": "object", "properties": {"body": schema}}
    tool = McpTool(Host(), "outlook", "create-calendar-event", "", takes)
    assert len(told({"body": json.dumps(body)}, tool)) == 2


@pytest.mark.parametrize(
    ("args", "names"),
    [
        # Two events, each with its own end.
        ({"events": [event("2026-12-25T13:00", "2026-12-25T14:00"),
                     event("2026-12-26T13:00", "2026-12-26T14:00")]},
         ["events[0].startTime and events[0].endTime",
          "events[1].startTime and events[1].endTime"]),
        ({"start_1": "2026-12-25", "start_2": "2026-12-26", "end_2": "2026-12-27"},
         ["start_1", "start_2 and end_2"]),
        # A series, which ends on a day of its own.
        ({"body": {"start": {"dateTime": "2026-12-25T13:00"},
                   "end": {"dateTime": "2026-12-25T14:00"},
                   "recurrence": {"range": {"startDate": "2026-12-25",
                                            "endDate": "2027-03-26"}}}},
         ["body.start and body.end",
          "body.recurrence.range.startDate and body.recurrence.range.endDate"]),
        # Not certain: other names, two ends, a zone on one of them only.
        ({"startTime": "2026-12-25T13:00", "endDate": "2026-12-26"},
         ["startTime", "endDate"]),
        ({"start": "2026-12-25", "end": "2026-12-26", "End": "2026-12-27"},
         ["start", "end", "End"]),
        ({"start": "2026-12-25T13:00", "end": "2026-12-25T19:00Z"}, ["start", "end"]),
        # An object with a time and more in it is no time itself.
        ({"event": {"date": "2026-12-25", "remindAt": "2026-12-24T09:00"}},
         ["event.date", "event.remindAt"]),
        ({"event": {"date": "2026-12-25", "with": ["Alice"]}}, ["event.date"]),
        ({"slot": {"date1": "2026-12-25", "date2": "2026-12-26"}},
         ["slot.date1", "slot.date2"]),
        ({"slot": {"dateTime": "2026-12-25T13:00", "date_time": "2026-12-26T13:00"}},
         ["slot.dateTime", "slot.date_time"]),
        ({"dates": ["2026-12-25", "soon"]}, ["dates[0]"]),
    ],
)  # fmt: skip
def test_only_a_start_and_the_end_that_is_its_own_are_paired(
    args: dict[str, Any], names: list[str]
) -> None:
    lines = [line for line in told(args) if not line.startswith("  ")]
    assert [line.partition(": ")[0] for line in lines] == names


def test_a_long_list_of_dates_is_cut_short() -> None:
    first = datetime(2026, 12, 25)
    dates = [(first + timedelta(days=n)).date().isoformat() for n in range(23)]
    lines = told({"dates": dates})
    assert len(lines) == 21 and lines[0] == f"dates[0]: {DAY}"
    assert lines[-1] == "(and 3 more dates or times)"
    # Nor is anything looked for without end.
    deep: Any = "2026-12-25"
    for _ in range(50):
        deep = {"in": [deep]}
    assert told({"x": deep}) == []


def test_an_argument_s_name_cannot_pass_for_hearth_s_words() -> None:
    # The model can make up an argument, and its name starts a line.
    forged = f"{DAY}, 1:30 PM to 2:30 PM"
    assert told({forged: "2026-12-25T13:00:00"}) == [f'"{forged}": {DAY}, 1:00 PM']
    blank = "Friday,\u3164December"  # a letter that shows as a space
    assert told({blank: "2026-12-25"}) == [f'"Friday,\\u3164December": {DAY}']
    # ... nor in a message's question, where a name shows with other text.
    out = question({f"{forged}\n  to": "a@x.example", "startTime": "2026-12-25"})
    assert out.splitlines()[2] == f'  "{forged}\\n  to": "a@x.example"'


def test_a_send_shows_its_time_after_who_it_goes_to() -> None:
    args = {
        "sendAt": "2026-12-25T18:30:00Z",
        "subject": "Numbers",
        "to": "alice@example.com",
    }
    assert question(args).splitlines()[2:] == [
        '  to: "alice@example.com"',
        '  subject: "Numbers"',
        f"  sendAt: {DAY}, 6:30 PM (UTC)",
        f"  {HERE}{DAY}, 1:30 PM",
        "  {",
        '    "sendAt": "2026-12-25T18:30:00Z"',
        "  }",
    ]


def test_a_day_named_to_is_shown_as_a_recipient_is_and_in_words() -> None:
    # Not a start and its end: they may be an event's old day and its new one.
    out = question({"from": "2026-12-25", "to": "2026-12-24", "room": 2})
    assert out.splitlines()[2:6] == [
        '  to: "2026-12-24"',
        f"  from: {DAY}",
        "  to: Thursday, December 24, 2026",
        "  {",
    ]


def test_a_reminder_keeps_its_own_words() -> None:
    tool = RemindTool()
    assert told({"when": "tomorrow 9am", "text": "call the dentist"}, tool) == []
    assert told({"when": "2026-12-25 18:00", "text": "call"}, tool) == [
        f"when: {DAY}, 6:00 PM"
    ]
