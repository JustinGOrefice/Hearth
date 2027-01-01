"""Dates and times in words, for the question before a tool call.

A calendar's tool takes ISO times. Asked to add a call from 1:30 to 2:30,
bonsai-2:27b sent `"startTime": "2026-12-25T13:00:00"`, and the question before
the call was answered yes without anyone noticing (#251). "Friday, December 25,
2026, 1:00 PM to 2:00 PM" is easier to check.

Everything here is worked out from the time's own numbers. The one piece of
the model's text that can come through is the name of a time zone Hearth
cannot read, which is quoted.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone, tzinfo
from datetime import time as clock_time
from zoneinfo import ZoneInfo

# In English whatever the system's locale is, as strftime's are not.
_DAYS = (
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
)  # fmt: skip
_MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
)  # fmt: skip

# A date, or a date and a time, with an offset or Z where it has one. Microsoft
# writes seven digits after the seconds.
_ISO = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"(?:[Tt ]([0-9]{1,2}):([0-9]{2})(?::([0-9]{2})(?:[.,][0-9]{1,12})?)?"
    r" ?([Zz]|[+-][0-9]{2}(?::?[0-9]{2})?)?)?"
)
# Read without time zone data, which Windows does not have: there it is tzdata,
# from the mcp extra (#403).
_UTC_NAMES = {"utc", "etc/utc", "gmt", "etc/gmt", "z"}
# How much of a zone's name is shown when Hearth cannot read it.
_ZONE_NAME_LIMIT = 60
_MIDNIGHT = clock_time()
_ALSO_DIFFERS = "The call also names a time zone that differs:"
_ALSO_UNREAD = "The call also names a time zone Hearth cannot read:"


@dataclass(frozen=True)
class Time:
    """A date or a time as a call gives it."""

    # What the clock shows there, with no time zone on it.
    wall: datetime
    # A date with no time.
    whole_day: bool = False
    # None when the call gives none, or one that Hearth cannot read.
    zone: tzinfo | None = None
    # The zone in words, also for one that cannot be read. Empty for none.
    zone_name: str = ""
    # What to say of a zone named beside a time that has an offset of its own,
    # when the two differ or Hearth cannot tell.
    beside: str = ""


def read_time(text: str, zone: str = "") -> Time | None:
    """The time that text is, or None for text that is anything else.

    zone: the name of a time zone the call gives beside it, if any. A time's
    own offset goes before it. All of the text has to be the time: a sentence
    with a date in it is a sentence. February 30 and 25:00 are not times.
    """
    found = _ISO.fullmatch(text.strip())
    if not found:
        return None
    year, month, day, hour, minute, second, offset = found.groups()
    try:
        wall = datetime(int(year), int(month), int(day), int(hour or 0),
                        int(minute or 0), int(second or 0))  # fmt: skip
        own = _offset(offset) if offset else None
    except ValueError:
        return None
    if hour is None:
        return Time(wall, whole_day=True)
    named, name = _named_zone(zone)
    if own is None:
        shown = f"time zone {name}" if name and not named else name
        return Time(wall, zone=named, zone_name=shown)
    given = Time(wall, zone=own, zone_name=_offset_name(own))
    if not name:
        return given
    if named is None:
        return replace(given, beside=f"{_ALSO_UNREAD} {name}.")
    there = _at(given, named)
    if there is None or there.replace(tzinfo=None) == wall:
        return given
    return replace(given, beside=f"{_ALSO_DIFFERS} {name}.")


def _offset(text: str) -> timezone:
    if text in "Zz":
        return timezone.utc
    digits = text[1:].replace(":", "").ljust(4, "0")
    if int(digits[2:]) > 59:
        raise ValueError(f"{text} is no offset")
    size = timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
    return timezone(-size if text[0] == "-" else size)


def _offset_name(zone: timezone) -> str:
    """UTC-05:00, as the system prompt writes an offset, or UTC for none."""
    minutes = int(zone.utcoffset(None).total_seconds()) // 60
    if not minutes:
        return "UTC"
    hours, rest = divmod(abs(minutes), 60)
    return f"UTC{'-' if minutes < 0 else '+'}{hours:02d}:{rest:02d}"


def _named_zone(name: str) -> tuple[tzinfo | None, str]:
    """A time zone by its IANA name, and the name to show. For a name Hearth
    cannot read, such as Windows' "Eastern Standard Time", None and the name
    in quotes: it is the model's text."""
    name = name.strip()
    if not name:
        return None, ""
    if name.lower() in _UTC_NAMES:
        return timezone.utc, "UTC"
    try:
        return ZoneInfo(name), name
    except (KeyError, ValueError, OSError):  # not found, not a name, a folder
        if len(name) > _ZONE_NAME_LIMIT:
            name = name[:_ZONE_NAME_LIMIT] + "..."
        return None, json.dumps(name)


def _at(given: Time, zone: tzinfo | None) -> datetime | None:
    """A time that has a zone, on the clock of another: the system's own for
    None. None for a time that clock cannot show, such as one in the year 1."""
    try:
        return given.wall.replace(tzinfo=given.zone).astimezone(zone)
    except (OverflowError, ValueError, OSError):
        return None


def can_pair(start: Time, end: Time) -> bool:
    """Whether a start and an end can be told as one: both have a time zone
    that Hearth can read, or neither has and they say the same of it."""
    if start.zone and end.zone:
        return True
    return start.zone is end.zone and start.zone_name == end.zone_name


def in_words(
    start: Time,
    end: Time | None = None,
    here: tzinfo | None = None,
    all_day: bool = False,
) -> list[str]:
    """A time, or a start and its end that `can_pair`, as a line to check:
    "Friday, December 25, 2026, 1:00 PM to 2:00 PM (UTC)". Then a line for
    each other thing to know, such as what time that is here.

    here: the computer's time zone; the system's own when None.
    all_day: the call says that the event is a whole day, or several.
    """
    given = [start] if end is None else [start, end]
    if all_day and all(one.wall.time() == _MIDNIGHT for one in given):
        # A calendar keeps such an event on its days in every time zone.
        return _all_day(*(one.wall for one in given))
    zones = [f" ({one.zone_name})" if one.zone_name else "" for one in given]
    if len(set(zones)) == 1:
        lines = [_span(given) + zones[0]]
    else:
        lines = [" to ".join(_full(o) + z for o, z in zip(given, zones, strict=True))]
    if start.zone:
        local = [_at(one, here) for one in given]
        clocks = [Time(at.replace(tzinfo=None)) for at in local if at]
        if len(clocks) == len(given) and any(
            there.wall != one.wall for there, one in zip(clocks, given, strict=True)
        ):
            lines.append(f"On this computer's clock: {_span(clocks)}")
    elif start.zone_name:
        lines.append(_UNREAD_ZONE)
    lines += dict.fromkeys(one.beside for one in given if one.beside)
    if all_day:
        lines.append("The call also says that this is all day.")
    if end is not None and _is_before(end, start):
        lines.append(_END_FIRST)
    elif end is not None and not all_day and _is_same_time(end, start):
        lines.append(_NO_LENGTH)
    return lines


_UNREAD_ZONE = (
    "Hearth cannot read that time zone, so it cannot say what time this is here."
)
_END_FIRST = "The end is before the start."
_NO_LENGTH = "The start and the end are the same time."


def _all_day(start: datetime, end: datetime | None = None) -> list[str]:
    """Whole days. Google's and Microsoft's calendars take the day after the
    last one as the end, which reads as a day too many. The same day for both
    is not pointed out: it can only be meant as that one day."""
    days = [Time(day, whole_day=True) for day in (start, end) if day]
    lines = [_span(days) + " (all day)"]
    if end and end < start:
        lines.append(_END_FIRST)
    elif end and end > start:
        last = _full(Time(end - timedelta(days=1), whole_day=True))
        lines.append(f"In Google and Outlook the last day is the one before: {last}.")
    return lines


def _is_before(end: Time, start: Time) -> bool:
    if end.whole_day or start.whole_day:
        return end.wall.date() < start.wall.date()
    if start.zone is None:
        return end.wall < start.wall
    # In UTC: Python compares two times of one zone by their clock alone.
    first, last = _at(start, timezone.utc), _at(end, timezone.utc)
    return first is not None and last is not None and last < first


def _is_same_time(end: Time, start: Time) -> bool:
    """Whether both are one moment, also when written in two time zones. Not
    for days: from a day to the same day is that day."""
    if end.whole_day or start.whole_day:
        return False
    if start.zone is None:
        return end.wall == start.wall
    first = _at(start, timezone.utc)
    return first is not None and first == _at(end, timezone.utc)


def _span(given: list[Time]) -> str:
    """One time, or a start and an end, with the day once if it is the same."""
    start, end = given[0], given[-1]
    if start.wall.date() != end.wall.date():
        return f"{_full(start)} to {_full(end)}"
    if len(given) == 1 or (start.whole_day and end.whole_day):
        return _full(start)
    if start.whole_day or end.whole_day:
        return f"{_full(start)} to {_full(end)}"
    return f"{_full(start)} to {_clock(end.wall)}"


def _full(given: Time) -> str:
    wall = given.wall
    day = f"{_DAYS[wall.weekday()]}, {_MONTHS[wall.month - 1]} {wall.day}, {wall.year}"
    return day if given.whole_day else f"{day}, {_clock(wall)}"


def _clock(wall: datetime) -> str:
    """1:00 PM, with the seconds only when there are any."""
    seconds = f":{wall.second:02d}" if wall.second else ""
    half = "AM" if wall.hour < 12 else "PM"
    return f"{wall.hour % 12 or 12}:{wall.minute:02d}{seconds} {half}"
