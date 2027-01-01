"""Reminders and timers (#166): reading a time, the file, the tools, notifications."""

from __future__ import annotations

import base64
import errno
import json
import os
import re
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path

import pytest

from hearth import notify, reminders
from hearth.permissions import PermissionPolicy
from hearth.reminders import TimeError, parse_repeat, parse_when
from hearth.tools import (
    WHERE_IT_SHOWS,
    RemindersTool,
    RemindTool,
    ToolContext,
    ToolError,
    list_reminders,
)

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    NEW_YORK = ZoneInfo("America/New_York")
except (ImportError, ZoneInfoNotFoundError):  # Windows without tzdata
    NEW_YORK = None  # type: ignore[assignment]

needs_zones = pytest.mark.skipif(NEW_YORK is None, reason="no time zone data")


# One of each kind that config.without_controls takes out.
CONTROLS = "a\x00b\x1bc\x7fd\x9fe\ufffef\uffffg"


def ny(*args: int) -> datetime:
    return datetime(*args, tzinfo=NEW_YORK)  # type: ignore[misc]


# Thursday 10 December 2026, 10:00 in New York.
NOW = (2026, 12, 10, 10, 0)


def when(text: str, at: tuple[int, ...] = NOW) -> datetime:
    return parse_when(text, ny(*at), NEW_YORK)


def wall(moment: datetime) -> tuple[int, ...]:
    return (moment.month, moment.day, moment.hour, moment.minute)


# -- reading a time ----------------------------------------------------------------


@needs_zones
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("in 20 minutes", (12, 10, 10, 20)),
        ("20 minutes", (12, 10, 10, 20)),
        ("20m", (12, 10, 10, 20)),
        ("in 1h30m", (12, 10, 11, 30)),
        ("in 1 hour and 30 minutes", (12, 10, 11, 30)),
        ("an hour and a half", (12, 10, 11, 30)),
        ("half an hour", (12, 10, 10, 30)),
        ("in ten seconds", (12, 10, 10, 0)),
        ("2 hours from now", (12, 10, 12, 0)),
        ("Remind me in 5 minutes.", (12, 10, 10, 5)),
        ("in 2 days", (12, 12, 10, 0)),
        ("in a week", (12, 17, 10, 0)),
        ("at 15:00", (12, 10, 15, 0)),
        ("15.30", (12, 10, 15, 30)),
        ("at 3pm", (12, 10, 15, 0)),
        ("at 3 p.m.", (12, 10, 15, 0)),
        ("at 3:45 PM", (12, 10, 15, 45)),
        ("at 3 o'clock", (12, 10, 15, 0)),
        ("noon", (12, 10, 12, 0)),
        ("midnight", (12, 11, 0, 0)),
        ("12 midnight", (12, 11, 0, 0)),
        ("12:00 midnight", (12, 11, 0, 0)),
        ("12 noon", (12, 10, 12, 0)),
        ("tomorrow 9am", (12, 11, 9, 0)),
        ("9am tomorrow", (12, 11, 9, 0)),
        ("tomorrow at 3", (12, 11, 15, 0)),
        ("tomorrow morning", (12, 11, 9, 0)),
        ("tomorrow", (12, 11, 9, 0)),
        ("day after tomorrow at 10:00", (12, 12, 10, 0)),
        ("tonight at 8", (12, 10, 20, 0)),
        ("this evening", (12, 10, 18, 0)),
        ("friday 14:30", (12, 11, 14, 30)),
        ("on Friday at 2pm", (12, 11, 14, 0)),
        ("thursday 11am", (12, 10, 11, 0)),
        ("next thursday", (12, 17, 9, 0)),
        ("monday", (12, 14, 9, 0)),
        ("2026-12-24 18:00", (12, 24, 18, 0)),
        ("2026-12-24T18:00", (12, 24, 18, 0)),
        ("2026-12-24 9:00", (12, 24, 9, 0)),
        ("2026-12-24T3:00", (12, 24, 3, 0)),
        ("dec 24 6pm", (12, 24, 18, 0)),
        ("24th December at 18:00", (12, 24, 18, 0)),
        # The minutes are not the day of the month.
        ("at 18:30 dec 24", (12, 24, 18, 30)),
        ("18.30 december 24th", (12, 24, 18, 30)),
        ("at 18:05 24 dec", (12, 24, 18, 5)),
        ("dec 12 midnight", (12, 12, 0, 0)),
        ("dec 11 in the morning", (12, 11, 9, 0)),
    ],
)
def test_reads_relative_and_absolute_times(
    text: str, expected: tuple[int, ...]
) -> None:
    assert wall(when(text)) == expected


@needs_zones
def test_a_clock_time_already_past_today_is_tomorrow() -> None:
    assert wall(when("at 9:00", (2026, 12, 10, 9, 30))) == (12, 10, 21, 0)
    assert wall(when("at 09:00", (2026, 12, 10, 9, 30))) == (12, 11, 9, 0)
    assert wall(when("at 8am", (2026, 12, 10, 9, 30))) == (12, 11, 8, 0)
    assert wall(when("at 15:00", (2026, 12, 10, 16, 0))) == (12, 11, 15, 0)
    # "at 9" is the next time the clock shows 9: 21:00 in the morning after 9.
    assert wall(when("at 9", (2026, 12, 10, 10, 0))) == (12, 10, 21, 0)
    assert wall(when("at 9", (2026, 12, 10, 22, 0))) == (12, 11, 9, 0)
    # A weekday whose time has passed today is next week's.
    assert wall(when("thursday 9am")) == (12, 17, 9, 0)


@needs_zones
def test_a_day_of_the_year_already_past_is_next_year() -> None:
    found = when("march 1 10am")
    assert (found.year, *wall(found)) == (2027, 3, 1, 10, 0)


@needs_zones
def test_tomorrow_just_after_midnight_is_the_day_that_has_begun() -> None:
    # At 00:30 on Friday the user has not gone to bed: "tomorrow at 9" is
    # Friday 9:00, in eight and a half hours.
    assert wall(when("tomorrow at 9am", (2026, 12, 11, 0, 30))) == (12, 11, 9, 0)
    assert wall(when("tomorrow at 9am", (2026, 12, 11, 5, 0))) == (12, 12, 9, 0)
    # A clock time alone still means the next one.
    assert wall(when("at 9am", (2026, 12, 11, 0, 30))) == (12, 11, 9, 0)
    assert wall(when("in 1 hour", (2026, 12, 10, 23, 30))) == (12, 11, 0, 30)


@needs_zones
def test_clocks_going_back() -> None:
    # 1 November 2026, 02:00 EDT becomes 01:00 EST.
    saturday = (2026, 10, 31, 9, 0)
    tomorrow = when("tomorrow 9am", saturday)
    assert wall(tomorrow) == (11, 1, 9, 0)
    assert tomorrow.utcoffset() == timedelta(hours=-5)
    elapsed = tomorrow.astimezone(timezone.utc) - ny(*saturday).astimezone(timezone.utc)
    assert elapsed == timedelta(hours=25)
    # Hours are hours on the clock of the world; days keep the time of day.
    assert wall(when("in 24 hours", saturday)) == (11, 1, 8, 0)
    assert wall(when("in 1 day", saturday)) == (11, 1, 9, 0)


@needs_zones
def test_clocks_going_forward() -> None:
    # 8 March 2026, 02:00 EST becomes 03:00 EDT: 02:30 never happens.
    found = when("tomorrow 2:30am", (2026, 3, 7, 12, 0))
    assert wall(found) == (3, 8, 3, 30)
    assert found.utcoffset() == timedelta(hours=-4)
    assert wall(when("in 3 hours", (2026, 3, 8, 0, 30))) == (3, 8, 4, 30)


@needs_zones
@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("", "no time was given"),
        ("whenever", "could not read 'whenever'"),
        ("at 25:00", "not a time of day"),
        ("at 13pm", "not a time of day"),
        ("in 0 minutes", "no time from now"),
        ("today 8am", "already passed"),
        ("2026-12-01 10:00", "already passed"),
        ("2026-02-30 10:00", "not a time"),
        ("tomorrow at 9 and then some", "could not read"),
    ],
)
def test_unreadable_and_past_times_are_errors(text: str, error: str) -> None:
    with pytest.raises(TimeError, match=error):
        when(text)


def read_at(asked: tuple[int, int, int], text: str) -> tuple[int, int, int]:
    """The day, hour and minute read at a day, hour and minute of December
    2026, on a clock without changes, so that Windows runs these too."""
    found = parse_when(text, datetime(2026, 12, *asked, tzinfo=AT.tzinfo), AT.tzinfo)
    return (found.day, found.hour, found.minute)


@pytest.mark.parametrize(
    ("asked", "text", "expected"),
    [
        # Thursday the 10th. The night of a day starts on its evening (#392).
        ((10, 20, 0), "tonight at midnight", (11, 0, 0)),
        ((10, 20, 0), "midnight tonight", (11, 0, 0)),
        ((10, 20, 0), "tonight at 12am", (11, 0, 0)),
        ((10, 20, 0), "tonight at 00:30", (11, 0, 30)),
        ((10, 20, 0), "tonight at 1am", (11, 1, 0)),
        ((10, 9, 0), "tonight at 1am", (11, 1, 0)),
        # What "am" as the answer about "tonight at 4:30" comes back as.
        ((10, 20, 0), "tonight at 4:30am", (11, 4, 30)),
        ((10, 20, 0), "tomorrow night at midnight", (12, 0, 0)),
        ((10, 20, 0), "tomorrow night at 1am", (12, 1, 0)),
        ((10, 20, 0), "thursday night at 1am", (11, 1, 0)),
        ((10, 20, 0), "friday night at midnight", (12, 0, 0)),
        ((10, 20, 0), "at 2am on friday night", (12, 2, 0)),
        ((10, 20, 0), "dec 24 at night at 1am", (25, 1, 0)),
        # Past midnight, in the night that Thursday's evening began.
        ((11, 0, 30), "tonight at 1am", (11, 1, 0)),
        ((11, 0, 30), "thursday night at 1am", (11, 1, 0)),
        ((11, 0, 30), "tonight at 12am", (12, 0, 0)),
        ((11, 0, 30), "tomorrow night at 12am", (12, 0, 0)),
        ((11, 0, 30), "tomorrow night at 1am", (12, 1, 0)),
        ((11, 0, 30), "friday night at 1am", (12, 1, 0)),
        ((11, 0, 30), "next friday night at 1am", (19, 1, 0)),
        ((11, 2, 0), "thursday night at 1am", (18, 1, 0)),
        ((11, 0, 30), "day after tomorrow at night at 1am", (14, 1, 0)),
        # An evening goes on as a night does (#415).
        ((10, 20, 0), "friday evening at midnight", (12, 0, 0)),
        ((10, 20, 0), "friday evening at 12am", (12, 0, 0)),
        ((10, 20, 0), "friday evening at 1am", (12, 1, 0)),
        ((10, 20, 0), "this evening at midnight", (11, 0, 0)),
        ((10, 20, 0), "tomorrow evening at midnight", (12, 0, 0)),
        ((11, 0, 30), "thursday evening at 1am", (11, 1, 0)),
        # The midnight that began today has always passed.
        ((10, 20, 0), "today at midnight", (11, 0, 0)),
        ((10, 20, 0), "midnight today", (11, 0, 0)),
        ((11, 0, 30), "today at midnight", (12, 0, 0)),
        ((10, 20, 0), "tonight at 12 midnight", (11, 0, 0)),
        ((10, 20, 0), "tonight at 1 in the morning", (11, 1, 0)),
        ((10, 20, 0), "1:30 in the morning tonight", (11, 1, 30)),
        ((10, 20, 0), "friday night at 1 o'clock in the morning", (12, 1, 0)),
        ((10, 20, 0), "12:30 in the morning", (11, 0, 30)),
        # Before midnight, or no night: as it was.
        ((10, 9, 0), "friday evening", (11, 18, 0)),
        ((10, 9, 0), "friday evening at 8", (11, 20, 0)),
        ((10, 9, 0), "friday evening at 5am", (11, 5, 0)),
        ((10, 9, 0), "tomorrow at 3 in the morning", (11, 3, 0)),
        ((10, 9, 0), "0:30 in the morning", (11, 0, 30)),
        ((10, 9, 0), "tonight at 8", (10, 20, 0)),
        ((10, 9, 0), "tonight at 11", (10, 23, 0)),
        ((10, 9, 0), "tonight at 5", (10, 17, 0)),
        ((10, 9, 0), "tonight at 23:00", (10, 23, 0)),
        ((11, 0, 30), "tonight at 11", (11, 23, 0)),
        ((10, 9, 0), "tonight at 1pm", (10, 13, 0)),
        ((10, 9, 0), "friday night", (11, 20, 0)),
        ((10, 9, 0), "friday night at 5am", (11, 5, 0)),
        ((10, 9, 0), "friday at midnight", (11, 0, 0)),
        ((10, 9, 0), "tomorrow at 1am", (11, 1, 0)),
        ((10, 9, 0), "midnight", (11, 0, 0)),
        ((10, 9, 0), "1am at night", (11, 1, 0)),
    ],
)
def test_a_night_goes_on_after_midnight(
    asked: tuple[int, int, int], text: str, expected: tuple[int, int, int]
) -> None:
    assert read_at(asked, text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("feb 29", (2028, 2, 29, 9, 0)),
        ("feb 29 at 9am", (2028, 2, 29, 9, 0)),
        ("29 february at 15:00", (2028, 2, 29, 15, 0)),
        ("feb 29 at night at 1am", (2028, 3, 1, 1, 0)),
        ("dec 31 at night at 1am", (2027, 1, 1, 1, 0)),
    ],
)
def test_on_new_years_day_last_evening_was_in_another_year(
    text: str, expected: tuple[int, ...]
) -> None:
    """The 29th of February was refused: 2028 has one, but the look at last
    evening's night began in 2026 and went only as far as 2027 (#392)."""
    found = parse_when(text, datetime(2027, 1, 1, 0, 30, tzinfo=AT.tzinfo), AT.tzinfo)
    assert (found.year, *wall(found)) == expected


@pytest.mark.parametrize(
    ("text", "with_am"),
    [
        ("tonight at 12", (11, 0, 0)),
        ("tonight at 1", (11, 1, 0)),
        ("2 tonight", (11, 2, 0)),
        ("tonight at 3:30", (11, 3, 30)),
        ("friday night at 12", (12, 0, 0)),
        ("tomorrow night at 4", (12, 4, 0)),
        ("12 at night", (11, 0, 0)),
        ("this evening at 12", (11, 0, 0)),
        ("friday evening at 12:30", (12, 0, 30)),
        ("1 in the evening", (11, 1, 0)),
    ],
)
def test_an_hour_that_is_not_at_night_is_asked_about_once_too(
    text: str, with_am: tuple[int, int, int]
) -> None:
    """As it is for a repeat (#325): these were noon and the afternoon."""
    with pytest.raises(TimeError, match="if the time is am or pm") as refused:
        read_at((10, 9, 0), text)
    # Not "with the day": "friday at 12am" is a day before "friday night at 12am".
    assert "then add it to the same words, as in " in str(refused.value)
    assert read_at((10, 9, 0), re.sub(r"\d[\d:]*", r"\g<0>am", text)) == with_am
    [shown] = re.findall(r"as in '([^']+)'", str(refused.value))
    assert read_at((10, 9, 0), shown) == (11, 0, 0)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("in 1h30", (10, 15, 30)),
        ("in 1:30", (10, 15, 30)),
        ("in 2h15", (10, 16, 15)),
        ("in 1h 30", (10, 15, 30)),
        ("in 0:45", (10, 14, 45)),
        ("in 15h30", (11, 5, 30)),
        ("1:30 from now", (10, 15, 30)),
        ("Remind me in 1h30.", (10, 15, 30)),
        # Not a duration: "in" is a filler word, or there is none.
        ("at 5 in the morning", (11, 5, 0)),
        ("in the morning", (11, 9, 0)),
        ("in the evening at 8", (10, 20, 0)),
        ("9 in the evening", (10, 21, 0)),
        ("15h30", (10, 15, 30)),
        ("at 15h30", (10, 15, 30)),
        ("tomorrow at 9h30", (11, 9, 30)),
    ],
)
def test_in_before_hours_and_minutes_is_a_duration(
    text: str, expected: tuple[int, int, int]
) -> None:
    assert read_at((10, 14, 0), text) == expected


@pytest.mark.parametrize(
    "text", ["in 5", "in 10", "in 30", "in five", "in 1.30", "5 from now"]
)
def test_a_number_without_a_unit_is_asked_about(text: str) -> None:
    """At 14:00, "in 5" was 17:00 and "in 10" was 22:00."""
    with pytest.raises(TimeError, match="Ask the user if it is minutes or") as refused:
        read_at((10, 14, 0), text)
    said = str(refused.value)
    assert said.startswith(f"{text!r} has no unit.")
    shown = re.findall(r"'([^']+)'", said)[1:]
    assert [read_at((10, 14, 0), t) for t in shown] == [(10, 14, 20), (10, 16, 0)]


@pytest.mark.parametrize(
    ("text", "error"),
    [("in 1:75", "not a time of day"), ("in 0:00", "no time from now")],
)
def test_hours_and_minutes_that_are_no_duration(text: str, error: str) -> None:
    with pytest.raises(TimeError, match=error):
        read_at((10, 14, 0), text)


@pytest.mark.parametrize(
    ("asked", "text", "expected"),
    [
        ((10, 20, 0), "in 1h30 tonight", (10, 21, 30)),
        ((10, 20, 0), "tonight in 1:30", (10, 21, 30)),
        ((10, 20, 0), "in 2 hours this evening", (10, 22, 0)),
        ((10, 23, 0), "in 2h30 tonight", (11, 1, 30)),
        ((11, 0, 30), "in 1h30 tonight", (11, 2, 0)),
        ((10, 10, 0), "in 1h30 today", (10, 11, 30)),
        # Today is the whole date, and the night that ends it.
        ((10, 4, 30), "in 3 hours today", (10, 7, 30)),
        ((10, 0, 30), "in 23 hours today", (10, 23, 30)),
        ((10, 20, 0), "in 6 hours today", (11, 2, 0)),
        # No duration, as before.
        ((10, 10, 0), "in the evening today", (10, 18, 0)),
        ((10, 10, 0), "today in the evening at 8", (10, 20, 0)),
    ],
)
def test_a_duration_may_say_that_it_ends_today(
    asked: tuple[int, int, int], text: str, expected: tuple[int, int, int]
) -> None:
    assert read_at(asked, text) == expected


@pytest.mark.parametrize(
    ("asked", "text", "ends"),
    [
        ((10, 9, 0), "in 1h30 tonight", "Thu 10 Dec, 10:30, which is not tonight"),
        ((10, 20, 0), "in 15h30 tonight", "Fri 11 Dec, 11:30, which is not tonight"),
        ((10, 20, 0), "in 10 hours today", "Fri 11 Dec, 06:00, which is not today"),
        ((10, 4, 30), "in 3 hours tonight", "Thu 10 Dec, 07:30, which is not tonight"),
    ],
)
def test_a_duration_that_ends_at_another_time_than_said_is_asked_about(
    monkeypatch: pytest.MonkeyPatch, asked: tuple[int, int, int], text: str, ends: str
) -> None:
    monkeypatch.setattr(reminders, "now", lambda: AT)
    monkeypatch.setattr(reminders, "zone", lambda: AT.tzinfo)
    with pytest.raises(TimeError, match="Ask the user") as refused:
        read_at(asked, text)
    assert ends in str(refused.value)


@pytest.mark.parametrize(
    ("year", "text", "expected"),
    [
        (2025, "feb 29 at 9am", (2028, 2, 29, 9, 0)),
        (2026, "feb 29 at 9am", (2028, 2, 29, 9, 0)),
        (2026, "29 february", (2028, 2, 29, 9, 0)),
        (2028, "feb 29 at 9am", (2032, 2, 29, 9, 0)),
        (2096, "feb 29 at 9am", (2104, 2, 29, 9, 0)),
    ],
)
def test_the_29th_of_february_is_in_the_next_year_that_has_one(
    year: int, text: str, expected: tuple[int, ...]
) -> None:
    found = parse_when(text, AT.replace(year=year), AT.tzinfo)
    assert (found.year, *wall(found)) == expected


@pytest.mark.parametrize("part", ["afternoon", "evening", "night"])
@pytest.mark.parametrize("hour", range(1, 13))
def test_in_the_morning_beside_another_part_of_the_day(hour: int, part: str) -> None:
    """A time is read only in the night that the other part names. Two parts
    joined by "and" are two times, and one of them would be lost."""
    clock = f"{hour} in the morning"
    in_the_night = part != "afternoon" and hour % 12 <= 4
    if in_the_night:
        expected = (12, hour % 12, 0)
        assert read_at((10, 9, 0), f"friday {part} at {clock}") == expected
        assert read_at((10, 9, 0), f"{clock} on friday {part}") == expected
        assert str(repeat(f"every friday {part} at {clock}")) == (
            f"every Saturday at {hour % 12:02}:00"
        )
    else:
        for text in (f"friday {part} at {clock}", f"{clock} on friday {part}"):
            with pytest.raises(TimeError, match="could not read"):
                read_at((10, 9, 0), text)
        with pytest.raises(TimeError, match="could not read"):
            parse_repeat(f"every friday {part} at {clock}")
    for text in (
        f"every day at {clock} and {part}",
        f"every monday at {clock} and in the {part}",
        f"every monday at {clock}, {part}",
        f"every monday at {clock} and every {part}",
        f"every monday {part} and at {clock}",
    ):
        with pytest.raises(TimeError, match="could not read"):
            parse_repeat(text)
    with pytest.raises(TimeError, match="could not read"):
        read_at((10, 9, 0), f"friday at {clock}, {part}")


@pytest.mark.parametrize("asked", [(10, 3, 0), (10, 9, 0)])
def test_the_morning_is_not_tonight(asked: tuple[int, int, int]) -> None:
    with pytest.raises(TimeError, match="could not read"):
        read_at(asked, "tonight at 8 in the morning")
    assert read_at((11, 0, 30), "tonight at 4am in the morning") == (11, 4, 0)


@pytest.mark.parametrize("text", ["feb 30 at 9am", "31 november"])
def test_a_day_no_year_has_is_no_date(text: str) -> None:
    with pytest.raises(TimeError, match="is not a date"):
        parse_when(text, AT, AT.tzinfo)


@needs_zones
def test_a_night_and_a_duration_across_a_clock_change() -> None:
    # 1 November 2026, 02:00 EDT becomes 01:00 EST: 01:00 comes twice, and
    # the first is meant.
    found = when("tonight at 1am", (2026, 10, 31, 20, 0))
    assert wall(found) == (11, 1, 1, 0)
    assert found.utcoffset() == timedelta(hours=-4)
    assert wall(when("tonight at 3am", (2026, 11, 1, 0, 30))) == (11, 1, 3, 0)
    assert wall(when("in 2h30", (2026, 11, 1, 0, 30))) == (11, 1, 2, 0)
    # 8 March 2026, 02:00 EST becomes 03:00 EDT: 02:30 never happens.
    assert wall(when("saturday night at 2:30am", (2026, 3, 7, 12, 0))) == (3, 8, 3, 30)
    assert wall(when("tonight at 2:30am", (2026, 3, 8, 0, 30))) == (3, 8, 3, 30)
    assert wall(when("in 1:30", (2026, 3, 8, 1, 0))) == (3, 8, 3, 30)
    # In Greenland 28 March ends at 23:00, so its 23:30 is 00:30 on the 29th.
    # That is not the 23:30 of the 29th, asked about at 00:10.
    nuuk = ZoneInfo("America/Nuuk")
    at = datetime(2026, 3, 29, 0, 10, tzinfo=nuuk)
    assert wall(parse_when("today at 23:30", at, nuuk)) == (3, 29, 23, 30)


@needs_zones
def test_an_iso_time_with_an_offset_is_kept() -> None:
    found = when("2026-12-24T18:00:00+00:00")
    assert found.utcoffset() == timedelta(hours=-5) and found.hour == 13


def test_reads_against_the_system_clock_without_a_zone() -> None:
    at = datetime.now().astimezone()
    assert parse_when("in 20 minutes", at) - at == timedelta(minutes=20)
    # From midday, whatever hour this runs at: before SMALL_HOURS_END
    # "tomorrow" is the day that has just begun, not the one after it.
    midday = at.replace(hour=12, minute=0, second=0, microsecond=0)
    found = parse_when("tomorrow 10:15", midday)
    assert (found.date(), found.hour, found.minute) == (
        midday.date() + timedelta(days=1), 10, 15,
    )  # fmt: skip


def test_until_says_how_long() -> None:
    at = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
    assert reminders.until(at + timedelta(minutes=20), at) == "in 20 minutes"
    assert reminders.until(at + timedelta(minutes=61), at) == "in 1 hour 1 minute"
    later = at + timedelta(days=2, hours=3, minutes=4)
    assert reminders.until(later, at) == "in 2 days 3 hours"
    assert reminders.until(at + timedelta(seconds=10), at) == "in under a minute"


# -- the file ----------------------------------------------------------------------

AT = datetime(2026, 12, 10, 10, 0, tzinfo=timezone(timedelta(hours=-5)))


def test_add_list_cancel_and_take_due(tmp_path: Path) -> None:
    path = tmp_path / "home" / "reminders.json"
    assert reminders.pending(path) == []
    later = reminders.add(
        path, "call the dentist", AT + timedelta(hours=5), "at 3pm", AT
    )
    soon = reminders.add(path, "tea", AT + timedelta(minutes=4), "in 4 minutes", AT)
    assert (later.id, soon.id) == (1, 2)
    assert [r.text for r in reminders.pending(path)] == ["tea", "call the dentist"]
    assert reminders.take_due(path, AT + timedelta(minutes=3)) == []
    assert reminders.take_due(path, AT + timedelta(minutes=5)) == [soon]
    # Taken once: a session and the watcher never both deliver it.
    assert reminders.take_due(path, AT + timedelta(minutes=5)) == []
    assert reminders.cancel(path, 9) is None
    assert reminders.cancel(path, 1) == later
    assert reminders.pending(path) == []
    # Numbers are not given out again, so "cancel 2" never meets a newer one.
    assert reminders.add(path, "x", AT + timedelta(hours=1), "", AT).id == 3
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == 1 and data["next"] == 4
    assert data["reminders"][0] == {
        "id": 3, "text": "x", "due": "2026-12-10T11:00:00-05:00", "asked": "",
        "set": "2026-12-10T10:00:00-05:00",
    }  # fmt: skip
    assert not list(path.parent.glob("*.tmp")) and not list(path.parent.glob("*.lock"))


def test_keys_and_entries_it_does_not_know_are_kept(tmp_path: Path) -> None:
    path = tmp_path / "reminders.json"
    path.write_text(json.dumps({
        "version": 1, "next": 5, "reminders": [
            {"id": 4, "text": "standup", "due": "2026-12-10T09:00:00-05:00",
             "repeat": "weekdays"},
            {"text": "broken by hand"},
        ],
    }), encoding="utf-8")  # fmt: skip
    reminders.add(path, "later", AT + timedelta(days=1), "", AT)
    entries = json.loads(path.read_text(encoding="utf-8"))["reminders"]
    assert entries[0]["repeat"] == "weekdays"
    assert entries[1] == {"text": "broken by hand"}
    assert entries[2]["id"] == 5
    assert [r.id for r in reminders.pending(path)] == [4, 5]


def test_a_file_that_is_not_json_is_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "reminders.json"
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(reminders.ReminderFileError, match="left it as it is"):
        reminders.add(path, "x", AT + timedelta(hours=1), "", AT)
    assert path.read_text(encoding="utf-8") == "{ not json"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("version", "one"),
        ("version", None),
        ("version", float("inf")),
        ("next", None),
        ("reminders", {"id": 2, "text": "existing reminder"}),
        ("reminders", None),
        ("reminders", [{"id": 2, "text": "old", "due": "0001-01-01T00:00:00+14:00"}]),
        ("reminders", [{"id": 2, "text": "old", "due": "9999-12-31T23:59:00-14:00"}]),
    ],
)
def test_unreadable_reminder_fields_do_not_change_file(
    tmp_path: Path, key: str, value: object
) -> None:
    path = tmp_path / "reminders.json"
    data = {
        "version": 1,
        "next": 3,
        "reminders": [
            {"id": 2, "text": "old", "due": AT.isoformat()},
        ],
        "future-key": "keep",
    }
    data[key] = value
    original = json.dumps(data).encode("utf-8")
    for operation in (
        lambda: reminders.pending(path),
        lambda: reminders.add(path, "new", AT + timedelta(hours=1), "", AT),
        lambda: reminders.cancel(path, 2),
        lambda: reminders.take_due(path, AT),
    ):
        path.write_bytes(original)
        with pytest.raises(
            reminders.ReminderFileError, match="left it as it is"
        ) as error:
            operation()
        message = str(error.value)
        assert "Fix it in an editor." in message
        if isinstance(value, list):
            assert repr(value[0]["text"]) in message
            assert repr(value[0]["due"]) in message
        else:
            assert f'"{key}"' in message
        assert path.read_bytes() == original
        assert not list(tmp_path.glob("*.lock"))
        assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("case", ["local-underflow", "oserror", "infinite-id"])
def test_bad_reminder_between_good_entries_names_value_and_preserves_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    path = tmp_path / "reminders.json"
    monkeypatch.setattr(reminders, "zone", lambda: timezone(timedelta(hours=-5)))
    bad: dict[str, object] = {
        "id": 2,
        "text": "water the plants",
        "due": AT.isoformat(),
    }
    if case == "local-underflow":
        # The UTC conversion succeeds, but local UTC-5 falls below year 1.
        bad["due"] = "0001-01-01T00:00:00Z"
    elif case == "oserror":
        # Windows can fail during local conversion even when UTC is in range.
        # Trigger the same failure deterministically on every platform.
        bad["due"] = "0026-12-10T15:00:00-05:00"
        in_zone = reminders._in_zone

        def fails_for_bad(moment: datetime, zone: tzinfo | None) -> datetime:
            if moment.year == 26:
                raise OSError(errno.EINVAL, "Invalid argument")
            return in_zone(moment, zone)

        monkeypatch.setattr(reminders, "_in_zone", fails_for_bad)
    else:
        # Reminder.read raises OverflowError before any due conversion.
        bad["id"] = float("inf")
    data = {
        "version": 1,
        "next": 4,
        "reminders": [
            {"id": 1, "text": "before", "due": AT.isoformat()},
            bad,
            {"id": 3, "text": "after", "due": (AT + timedelta(hours=1)).isoformat()},
        ],
    }
    original = json.dumps(data).encode("utf-8")
    for operation in (
        lambda: reminders.pending(path),
        lambda: reminders.add(path, "new", AT + timedelta(hours=1), "", AT),
        lambda: reminders.cancel(path, 2),
        lambda: reminders.take_due(path, AT),
    ):
        path.write_bytes(original)
        with pytest.raises(reminders.ReminderFileError) as error:
            operation()
        message = str(error.value)
        assert repr(bad["text"]) in message
        assert repr(bad["due"]) in message
        assert "Fix it in an editor." in message
        assert path.read_bytes() == original
        assert not list(tmp_path.glob("*.lock"))
        assert not list(tmp_path.glob("*.tmp"))


def test_legacy_reminder_fields_keep_defaults_and_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "reminders.json"
    for contents in ("", "{}"):
        path.write_text(contents, encoding="utf-8")
        assert reminders.pending(path) == []
        assert reminders.add(path, "new", AT, "", AT).id == 1
    data = {
        "version": "1",
        "next": "3",
        "reminders": [
            {"id": 2, "text": "old", "due": AT.isoformat(), "future": True},
            {"text": "unreadable entry"},
        ],
        "future-key": "keep",
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    assert reminders.add(path, "new", AT, "", AT).id == 3
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["reminders"][:2] == data["reminders"]
    assert saved["future-key"] == "keep"


CAFE = (
    '{"version": 1, "next": 5, "reminders": [{"id": 4, "text": "café", '
    '"due": "2026-12-10T09:00:00-05:00"}]}\r\n'
)


@pytest.mark.parametrize(
    "data",
    [
        # What Windows PowerShell 5.1 writes (#394): Set-Content -Encoding utf8,
        b"\xef\xbb\xbf" + CAFE.encode("utf-8"),
        # and > or Out-File.
        b"\xff\xfe" + CAFE.encode("utf-16-le"),
        b"\xfe\xff" + CAFE.encode("utf-16-be"),
    ],
    ids=["utf-8 with a mark", "utf-16 le", "utf-16 be"],
)
def test_a_file_with_a_byte_order_mark_is_read_and_written_back_without(
    tmp_path: Path, data: bytes
) -> None:
    path = tmp_path / "reminders.json"
    path.write_bytes(data)
    assert [r.text for r in reminders.pending(path)] == ["café"]
    assert path.read_bytes() == data  # only a change writes it back
    reminders.add(path, "later", AT + timedelta(days=1), "", AT)
    written = path.read_bytes()
    assert written.startswith(b"{")
    entries = json.loads(written.decode("utf-8"))["reminders"]
    assert [entry["text"] for entry in entries] == ["café", "later"]


@pytest.mark.parametrize(
    "data",
    [
        CAFE.encode("cp1252"),  # PowerShell's plain Set-Content
        b"\xff\xfe" + CAFE.encode("utf-16-le")[:-1],  # cut off within a letter
        # These were read, with a NUL beside each letter, and called invalid
        # JSON (#417).
        CAFE.replace("é", "e").encode("utf-16-le"),
        b"\xff\xfe\0\0" + CAFE.encode("utf-32-le"),
    ],
    ids=["code page", "cut utf-16", "utf-16 without a mark", "utf-32"],
)
def test_a_file_in_another_encoding_is_left_alone(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "reminders.json"
    path.write_bytes(data)
    problem = re.escape(f"{path} is not saved as UTF-8, so Hearth has left it as it is")
    with pytest.raises(reminders.ReminderFileError, match=problem):
        reminders.pending(path)
    with pytest.raises(reminders.ReminderFileError, match=problem):
        reminders.take_due(path, AT)
    with pytest.raises(reminders.ReminderFileError, match=problem):
        reminders.add(path, "x", AT + timedelta(hours=1), "", AT)
    assert path.read_bytes() == data


def test_a_lock_that_cannot_be_written_is_closed_and_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On Windows a full disk left the lock there, still open: the error said
    # another process had the file, and the next reminder waited for the lock.
    handles: list[int] = []

    def full(handle: int, data: bytes) -> int:
        handles.append(handle)
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    path = tmp_path / "reminders.json"
    with monkeypatch.context() as patched:
        patched.setattr(os, "write", full)
        with pytest.raises(reminders.ReminderFileError, match="No space left"):
            reminders.add(path, "x", AT + timedelta(hours=1), "", AT)
    with pytest.raises(OSError):  # closed
        os.fstat(handles[0])
    assert list(tmp_path.iterdir()) == []


def test_writers_at_once_lose_nothing(tmp_path: Path) -> None:
    """A session adding reminders while the watcher takes the due ones."""
    path = tmp_path / "reminders.json"
    errors: list[Exception] = []

    def session(start: int) -> None:
        try:
            for i in range(15):
                due = AT + timedelta(minutes=start + i) if i % 2 else AT
                reminders.add(path, f"r{start + i}", due, "", AT)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    taken: list[reminders.Reminder] = []

    def watcher() -> None:
        try:
            for _ in range(30):
                taken.extend(reminders.take_due(path, AT))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=session, args=(n * 100,)) for n in range(3)]
    threads.append(threading.Thread(target=watcher))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    taken.extend(reminders.take_due(path, AT))
    left = reminders.pending(path)
    assert len(taken) + len(left) == 45
    assert len({r.id for r in taken + left}) == 45
    assert all(r.due == AT for r in taken) and all(r.due > AT for r in left)


def test_a_lock_left_by_a_dead_process_is_taken_over(tmp_path: Path) -> None:
    path = tmp_path / "reminders.json"
    lock = tmp_path / "reminders.lock"
    lock.write_text("12345")
    old = time.time() - reminders.LOCK_STALE - 5
    os.utime(lock, (old, old))
    reminders.add(path, "x", AT + timedelta(hours=1), "", AT)
    assert not lock.exists()


def test_a_held_lock_is_waited_for_then_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reminders, "LOCK_WAIT", 0.1)
    (tmp_path / "reminders.lock").write_text("12345")
    with pytest.raises(reminders.ReminderFileError, match="If no other Hearth"):
        reminders.add(tmp_path / "reminders.json", "x", AT, "", AT)


def refuse_lock(monkeypatch: pytest.MonkeyPatch, times: int) -> list[str]:
    """Make the lock file refuse to be made, as Windows does while one of the
    same name is still being deleted; returns a list of each refusal."""
    real_open = os.open
    refused: list[str] = []

    def opener(file: str | os.PathLike[str], flags: int, *args: int) -> int:
        if str(file).endswith(".lock") and len(refused) < times:
            refused.append(str(file))
            raise PermissionError(13, "Permission denied", str(file))
        return real_open(file, flags, *args)

    monkeypatch.setattr(os, "open", opener)
    return refused


def test_a_lock_still_being_deleted_is_waited_for_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reminders, "WINDOWS", True)
    refused = refuse_lock(monkeypatch, times=3)
    path = tmp_path / "reminders.json"
    reminders.add(path, "x", AT + timedelta(hours=1), "", AT)
    assert len(refused) == 3
    assert [r.text for r in reminders.pending(path)] == ["x"]
    assert not (tmp_path / "reminders.lock").exists()


@pytest.mark.parametrize("windows", [True, False])
def test_a_folder_that_refuses_the_lock_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, windows: bool
) -> None:
    """At the deadline on Windows, where the refusal can pass; at once elsewhere."""
    monkeypatch.setattr(reminders, "WINDOWS", windows)
    monkeypatch.setattr(reminders, "LOCK_WAIT", 0.1)
    refused = refuse_lock(monkeypatch, times=1000)
    path = tmp_path / "reminders.json"
    with pytest.raises(reminders.ReminderFileError, match="Permission denied"):
        reminders.add(path, "x", AT + timedelta(hours=1), "", AT)
    assert (len(refused) > 1) is windows
    assert not path.exists()


def test_announcement_says_when_a_missed_reminder_was_due(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A time in another year than now is shown with its year.
    monkeypatch.setattr(reminders, "now", lambda: AT)
    reminder = reminders.Reminder(1, "call the dentist", AT, "at 10")
    assert reminders.announcement(reminder, AT + timedelta(seconds=30)) == (
        "call the dentist"
    )
    late = reminders.announcement(reminder, AT + timedelta(hours=3))
    assert late.startswith("call the dentist (due Thu 10 Dec, ")


def test_heartbeat(tmp_path: Path) -> None:
    home = tmp_path / "home"
    assert not reminders.watcher_running(home, AT)
    reminders.beat(home, AT)
    assert reminders.watcher_running(home, AT + timedelta(seconds=60))
    assert not reminders.watcher_running(home, AT + timedelta(minutes=5))
    reminders.stop_beating(home)
    assert not reminders.watcher_running(home, AT)


# -- the tools ---------------------------------------------------------------------


@pytest.fixture
def ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    monkeypatch.setattr(reminders, "now", lambda: AT)
    monkeypatch.setattr(reminders, "zone", lambda: AT.tzinfo)
    return ToolContext(cwd=tmp_path, memory_path=tmp_path / "home" / "memory.md")


def test_remind_states_the_time_it_understood(ctx: ToolContext) -> None:
    out = RemindTool().run({"when": "in 20 minutes", "text": "tea"}, ctx)
    assert out == "Reminder 1 set for Thu 10 Dec, 10:20 (in 20 minutes): tea"
    out = RemindTool().run({"when": "tomorrow 9am", "text": " call  mum "}, ctx)
    assert out == "Reminder 2 set for Fri 11 Dec, 09:00 (in 23 hours): call mum"
    assert ctx.reminders_file == ctx.memory_path.parent / "reminders.json"
    [first, _] = reminders.pending(ctx.reminders_file)
    assert first.asked == "in 20 minutes"


def test_remind_says_where_it_shows_without_the_watcher(ctx: ToolContext) -> None:
    # In VS Code and after hearth -p nothing said that it would not show there
    # (#397). A chat in the terminal shows it, and the watcher does anywhere.
    asked = {"when": "in 20 minutes", "text": "tea"}
    answer = "set for Thu 10 Dec, 10:20 (in 20 minutes): tea"
    ctx.no_terminal_chat = True
    assert RemindTool().run(asked, ctx) == f"Reminder 1 {answer}\n{WHERE_IT_SHOWS}"
    reminders.beat(ctx.reminders_file.parent, AT - timedelta(seconds=30))
    assert RemindTool().run(asked, ctx) == f"Reminder 2 {answer}"
    reminders.beat(ctx.reminders_file.parent, AT - timedelta(minutes=5))
    assert RemindTool().run(asked, ctx) == f"Reminder 3 {answer}\n{WHERE_IT_SHOWS}"
    ctx.no_terminal_chat = False
    assert RemindTool().run(asked, ctx) == f"Reminder 4 {answer}"


def test_remind_errors_tell_the_model_how_to_say_it(ctx: ToolContext) -> None:
    with pytest.raises(ToolError, match="'in 20 minutes', 'at 15:00'"):
        RemindTool().run({"when": "soonish", "text": "tea"}, ctx)
    with pytest.raises(ToolError, match="already passed"):
        RemindTool().run({"when": "today 9am", "text": "tea"}, ctx)
    for text in (" ", "\x00", "\x1b \x07"):
        with pytest.raises(ToolError, match="text is empty"):
            RemindTool().run({"when": "in 5 minutes", "text": text}, ctx)
    assert not ctx.reminders_file.exists()


def test_remind_saves_no_control_characters(ctx: ToolContext) -> None:
    # A NUL ended the watcher when the reminder was due (#500).
    asked = {"when": "in 5\x00minutes", "text": f"{CONTROLS}\nhigh"}
    answer = RemindTool().run(asked, ctx)
    assert answer.endswith("10:05 (in 5 minutes): a b c d e f g high")
    [saved] = json.loads(ctx.reminders_file.read_text(encoding="utf-8"))["reminders"]
    assert (saved["text"], saved["asked"]) == ("a b c d e f g high", "in 5 minutes")


def test_reminders_lists_and_cancels(ctx: ToolContext) -> None:
    tool = RemindersTool()
    assert tool.run({}, ctx) == "No reminders are set."
    RemindTool().run({"when": "at 3pm", "text": "dentist"}, ctx)
    RemindTool().run({"when": "in 5 minutes", "text": "tea"}, ctx)
    assert tool.run({}, ctx) == (
        "Reminders:\n"
        "2. Thu 10 Dec, 10:05 (in 5 minutes): tea\n"
        "1. Thu 10 Dec, 15:00 (in 5 hours): dentist"
    )
    assert tool.run({"cancel": "#2"}, ctx) == "Cancelled reminder 2: tea"
    with pytest.raises(ToolError, match="no reminder 2.*\n1. Thu 10 Dec, 15:00"):
        tool.run({"cancel": 2}, ctx)
    with pytest.raises(ToolError, match="cancel takes a reminder's number"):
        tool.run({"cancel": "tea"}, ctx)


def test_setting_and_cancelling_ask_first_but_listing_does_not() -> None:
    asked: list[str] = []

    def confirm(tool, args, outside, cwd) -> str:
        asked.append(tool.name)
        return "n"

    policy = PermissionPolicy("ask", confirm)
    assert not policy.check(RemindTool(), {"when": "in 1 hour", "text": "x"}).allowed
    assert policy.check(RemindersTool(), {}).allowed
    assert not policy.check(RemindersTool(), {"cancel": 1}).allowed
    assert asked == ["remind", "reminders"]


# -- notifications -----------------------------------------------------------------


def which(*present: str):
    return lambda name: f"/usr/bin/{name}" if name in present else None


def test_linux_uses_notify_send() -> None:
    argv = notify.command("tea; rm -rf ~", on="linux", which=which("notify-send"))
    assert argv == ["/usr/bin/notify-send", "--app-name=Hearth", "--", notify.TITLE,
                    "tea; rm -rf ~"]  # fmt: skip
    argv = notify.command("- buy milk", on="linux", which=which("notify-send"))
    assert argv is not None and argv[-3:] == ["--", notify.TITLE, "- buy milk"]
    assert notify.command("tea", on="linux", which=which()) is None


def test_macos_passes_the_text_as_an_argument_not_as_script() -> None:
    argv = notify.command('say "hi" \\', on="macos", which=which("osascript"))
    assert argv is not None and argv[0] == "/usr/bin/osascript"
    assert argv[-2:] == [notify.TITLE, 'say "hi" \\']
    assert "item 2 of argv" in " ".join(argv)


@pytest.mark.parametrize("on", ["windows", "wsl"])
def test_windows_and_wsl_show_a_toast_through_windows_powershell(on: str) -> None:
    text = 'Tea\'s ready <now> & "hot" ☕'
    argv = notify.command(text, on=on, which=which("powershell.exe"))
    assert argv is not None and argv[0] == "/usr/bin/powershell.exe"
    assert argv[1:4] == ["-NoProfile", "-NonInteractive", "-EncodedCommand"]
    script = base64.b64decode(argv[4]).decode("utf-16-le")
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    # The text is in the script only as base64, so no quote in it can end a
    # string there.
    assert f"$body = Text '{encoded}'" in script and "Tea" not in script
    assert "ToastNotificationManager" in script and "{app}" not in script


def test_wsl_finds_powershell_on_the_windows_drive() -> None:
    argv = notify.command("tea", on="wsl", which=which())
    assert argv is not None and argv[0].startswith("/mnt/c/Windows/System32/")
    assert notify.command("tea", on="windows", which=which()) is None


def test_notify_reports_why_it_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(notify, "system", lambda: "linux")
    monkeypatch.setattr(notify.shutil, "which", which("notify-send"))
    calls: list[list[str]] = []

    def ok(argv: list[str]) -> subprocess.CompletedProcess[bytes]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    assert notify.notify("tea", run=ok) is None and calls[0][-1] == "tea"

    def fails(argv: list[str]) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(argv, 1, b"", b"no D-Bus session")

    assert notify.notify("tea", run=fails) == (
        "/usr/bin/notify-send failed: no D-Bus session"
    )

    def missing(argv: list[str]) -> subprocess.CompletedProcess[bytes]:
        raise FileNotFoundError(2, "No such file")

    assert re.match(
        r"/usr/bin/notify-send failed: ", notify.notify("t", run=missing) or ""
    )
    monkeypatch.setattr(notify.shutil, "which", which())
    assert notify.notify("tea") == "Hearth has no way to show a notification on linux"


@pytest.mark.parametrize("on", ["linux", "macos", "windows", "wsl"])
@pytest.mark.parametrize(
    ("text", "shown"),
    [
        # A model can write half an emoji. It ended the watcher, which then
        # showed none of the reminders after it (#395).
        ("tea \ud83d", "tea \ufffd"),
        # So did a NUL (#500). A toast failed for some of the others.
        (CONTROLS, "a b c d e f g"),
    ],
)
def test_a_reminder_with_an_odd_character_is_shown(
    monkeypatch: pytest.MonkeyPatch, on: str, text: str, shown: str
) -> None:
    monkeypatch.setattr(notify, "system", lambda: on)
    monkeypatch.setattr(notify.shutil, "which", lambda name: name)
    calls: list[list[str]] = []

    def run(argv: list[str]) -> subprocess.CompletedProcess[bytes]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    assert notify.notify(text, run=run) is None
    body = calls[0][-1]
    if on in ("windows", "wsl"):
        script = base64.b64decode(body).decode("utf-16-le")
        encoded = script.split("$body = Text '")[1].split("'")[0]
        body = base64.b64decode(encoded).decode("utf-8")
    assert body == shown


def test_a_reminder_given_back_keeps_every_key(tmp_path: Path) -> None:
    path = tmp_path / "reminders.json"
    entry = {"id": 4, "text": "standup", "due": "2026-12-10T09:00:00-05:00",
             "asked": "at 9", "set": "2026-12-09T17:00:00-05:00",
             "repeat": "weekdays"}  # fmt: skip
    path.write_text(json.dumps({"version": 1, "next": 5, "reminders": [entry]}),
                    encoding="utf-8")  # fmt: skip
    [taken] = reminders.take_due(path, AT, watcher=True)
    reminders.give_back(path, taken)
    [back] = json.loads(path.read_text(encoding="utf-8"))["reminders"]
    assert back == {**entry, "unshown": True}
    # The watcher leaves it for a session; a session takes it.
    assert reminders.take_due(path, AT, watcher=True) == []
    assert [r.id for r in reminders.take_due(path, AT)] == [4]


# -- repeats -----------------------------------------------------------------------


def repeat(text: str) -> reminders.Repeat:
    found = parse_repeat(text)
    assert found is not None, f"{text!r} was not read as a repeat"
    return found


@needs_zones
@pytest.mark.parametrize(
    ("text", "understood", "first"),
    [
        ("every day at 8am", "every day at 08:00", (12, 11, 8, 0)),
        ("daily at 9", "every day at 09:00", (12, 11, 9, 0)),
        ("everyday at 11:15", "every day at 11:15", (12, 10, 11, 15)),
        ("every weekday at 9", "every weekday at 09:00", (12, 11, 9, 0)),
        ("weekdays at 9:30", "every weekday at 09:30", (12, 11, 9, 30)),
        ("every monday at 10", "every Monday at 10:00", (12, 14, 10, 0)),
        ("Remind me at 10 on Mondays.", "every Monday at 10:00", (12, 14, 10, 0)),
        ("every monday and thursday at 6pm", "every Monday and Thursday at 18:00",
         (12, 10, 18, 0)),
        ("each mon, wed and fri at noon", "every Monday, Wednesday and Friday at 12:00",
         (12, 11, 12, 0)),
        ("every weekend at 10", "every Saturday and Sunday at 10:00", (12, 12, 10, 0)),
        # The time due now is not later than now: the first is next week's.
        ("every thursday at 10am", "every Thursday at 10:00", (12, 17, 10, 0)),
        # As "tomorrow at 3" is, and "tomorrow morning".
        ("every day at 3", "every day at 15:00", (12, 10, 15, 0)),
        ("every evening at 8", "every day at 20:00", (12, 10, 20, 0)),
        ("every morning", "every day at 09:00", (12, 11, 9, 0)),
        ("every monday morning", "every Monday at 09:00", (12, 14, 9, 0)),
        ("every weekday in the evening", "every weekday at 18:00", (12, 10, 18, 0)),
        ("9pm every night", "every day at 21:00", (12, 10, 21, 0)),
        # Said outright, so there is nothing to ask.
        ("every evening at 5am", "every day at 05:00", (12, 11, 5, 0)),
        ("every night at 12am", "every day at 00:00", (12, 11, 0, 0)),
        ("every night at 06:00", "every day at 06:00", (12, 11, 6, 0)),
        ("every evening at 5", "every day at 17:00", (12, 10, 17, 0)),
        # A night goes on after midnight, as "friday night at 1am" does (#415).
        ("every friday night at 1am", "every Saturday at 01:00", (12, 12, 1, 0)),
        ("every sunday night at midnight", "every Monday at 00:00", (12, 14, 0, 0)),
        ("every friday evening at 12am", "every Saturday at 00:00", (12, 12, 0, 0)),
        ("every friday night at 1 in the morning", "every Saturday at 01:00",
         (12, 12, 1, 0)),
        ("every weekday night at 00:30",
         "every Tuesday, Wednesday, Thursday, Friday and Saturday at 00:30",
         (12, 11, 0, 30)),
        ("every night at 1am", "every day at 01:00", (12, 11, 1, 0)),
        ("every friday night at 11", "every Friday at 23:00", (12, 11, 23, 0)),
        ("every friday night at 5am", "every Friday at 05:00", (12, 11, 5, 0)),
        ("every friday at 1am", "every Friday at 01:00", (12, 11, 1, 0)),
        ("every friday at midnight", "every Friday at 00:00", (12, 11, 0, 0)),
        ("every friday at 12 midnight", "every Friday at 00:00", (12, 11, 0, 0)),
        ("every monday at 9 in the morning", "every Monday at 09:00", (12, 14, 9, 0)),
        ("every monday at 9 in the morning and friday",
         "every Monday and Friday at 09:00", (12, 11, 9, 0)),
        ("every morning at 8 in the morning", "every day at 08:00", (12, 11, 8, 0)),
    ],
)  # fmt: skip
def test_reads_a_repeat_and_its_first_time(
    text: str, understood: str, first: tuple[int, ...]
) -> None:
    found = repeat(text)
    assert str(found) == understood
    assert wall(found.after(ny(*NOW), NEW_YORK)) == first


@pytest.mark.parametrize(
    "text",
    [
        "every", "every hour", "every 2 hours", "every 2 days at 9", "hourly",
        "weekly", "monthly", "every month on the 1st at 9", "every year at 9",
        "every other friday", "every other friday at 3", "every 3 mondays",
        "every first monday at 9", "every day at 8am and 8pm",
        "every monday at 9 and thursday at 10", "every weekday except friday at 9",
        "every day until friday at 9", "every day at 9 for 2 weeks",
        "daily on weekdays at 9", "every morning and evening at 8",
        "every day at 8 tonight", "in 3 weekdays", "every morning this weekend",
        "every evening this friday at 8", "every weekday this week at 9",
    ],
)  # fmt: skip
def test_a_repeat_it_does_not_do_is_refused_with_those_it_does(text: str) -> None:
    with pytest.raises(TimeError) as refused:
        parse_repeat(text)
    said = str(refused.value)
    assert said.startswith(f"Hearth could not read {text!r} as a repeat.")
    assert reminders.REPEAT_EXAMPLES in said and "tell the user so" in said


@pytest.mark.parametrize("text", ["every day", "daily", "every monday", "weekdays"])
def test_a_repeat_with_no_time_of_day_is_not_guessed(text: str) -> None:
    with pytest.raises(TimeError, match="gives no time of day. Ask the user for one"):
        parse_repeat(text)


@pytest.mark.parametrize(
    "text",
    ["every night at 12", "every night at 1", "every evening at 4",
     "every friday night at 12:30"],
)  # fmt: skip
def test_an_hour_that_is_not_at_night_is_asked_about(text: str) -> None:
    """Hearth reads 12 as noon and 1 as 13:00, and does midnight every day:
    the user must not be told that it does not."""
    with pytest.raises(TimeError, match="if the time is am or pm") as refused:
        parse_repeat(text)
    assert "do not work" not in str(refused.value)
    for shown in re.findall(r"as in '([^']+)'", str(refused.value)):
        assert str(repeat(shown)) == "every day at 00:00"
    # The answer goes into the same words: "every friday at 12am" is a day early.
    assert "then add it to the same words, as in " in str(refused.value)


@pytest.mark.parametrize(
    "text",
    [
        "every day at 8am and in the evening", "every evening and at 8am",
        "every day at 9 and in the evening", "every morning and at 5",
        "every day at noon and in the evening",
        "every friday at 4am and in the evening",
        "every friday at midnight and in the evening",
        "every evening and at 4 in the morning",
        "at 4 in the morning every day and in the evening",
        "every monday at 9 and thursday afternoon",
        "every friday evening and saturdays at 6",
        # A second day between the two.
        "mondays at 4 in the morning, fridays in the evening",
        "every monday at 9 thursday afternoon",
        # A comma or a second "every", and a clock time that this part of the day does not have.
        "every day at 8am, in the evening", "every evening, at 8am",
        "every morning, at 3pm", "every evening, at noon",
        "every friday at 4am, in the evening", "every afternoon, at 9am",
        "every day at 4 in the morning, in the evening",
        "every day at 4 in the morning, every evening",
        "every day at 8am every evening",
        # An "and" between two days.
        "8am on mondays and fridays in the evening",
        "every evening on mondays and fridays at 4 in the morning",
    ],
)  # fmt: skip
def test_a_repeat_at_two_times_is_refused(text: str) -> None:
    """One of them was set and the other lost without a word (#473)."""
    with pytest.raises(TimeError, match="at one time of day"):
        parse_repeat(text)


@pytest.mark.parametrize(
    ("text", "understood"),
    [
        ("every friday and saturday night at 1 in the morning",
         "every Saturday and Sunday at 01:00"),
        ("at 1 in the morning every friday and saturday night",
         "every Saturday and Sunday at 01:00"),
        ("every monday and thursday evening at 6", "every Monday and Thursday at 18:00"),
        ("at 6 every monday and every thursday evening",
         "every Monday and Thursday at 18:00"),
        ("at 6 on mondays and on thursdays in the evening",
         "every Monday and Thursday at 18:00"),
        ("at 6 every friday evening and every monday",
         "every Monday and Friday at 18:00"),
        ("every monday morning at 9 and every friday",
         "every Monday and Friday at 09:00"),
        ("every day and at 6 in the evening", "every day at 18:00"),
        ("every morning on weekdays at 8", "every weekday at 08:00"),
        ("every evening, at 6", "every day at 18:00"),
        ("every day at 6, in the evening", "every day at 18:00"),
        ("every day at 4, in the morning", "every day at 04:00"),
        ("every weekday, in the morning, at 8:30", "every weekday at 08:30"),
        ("on weekdays at 6 every evening", "every weekday at 18:00"),
        ("every friday night, at 1am", "every Saturday at 01:00"),
        ("every day, at 8am in the evening", "every day at 08:00"),
        ("remind me, every day at 9!", "every day at 09:00"),
    ],
)  # fmt: skip
def test_a_part_of_the_day_beside_its_own_time_is_one_time(
    text: str, understood: str
) -> None:
    assert str(repeat(text)) == understood


@pytest.mark.parametrize("text", ["evening and ", "in the morning at ", "every day, "])
def test_a_very_long_repeat_is_read_at_once(text: str) -> None:
    """8,000 characters of "evening and " took 11 seconds (#473)."""
    long = "at 4 in the morning every day " + text * (8000 // len(text))
    start = time.perf_counter()
    with pytest.raises(TimeError):
        parse_repeat(long)
    with pytest.raises(TimeError):
        parse_when(long, AT, AT.tzinfo)
    assert time.perf_counter() - start < 2


def test_a_repeat_at_no_time_of_day_is_an_error() -> None:
    with pytest.raises(TimeError, match="every day at 25:00 is not a time of day"):
        parse_repeat("every day at 25:00")


@pytest.mark.parametrize(
    "text", ["in 20 minutes", "at 9", "monday at 9", "tues at 9", "tomorrow", ""]
)
def test_a_single_reminder_is_not_a_repeat(text: str) -> None:
    assert parse_repeat(text) is None


@needs_zones
def test_the_model_is_only_shown_times_that_can_be_read() -> None:
    parameters = RemindTool().schema()["function"]["parameters"]
    shown = RemindTool.description + parameters["properties"]["when"]["description"]
    assert "'every weekday at 9'" in shown
    for text in re.findall(r"'([^']+)'", shown.replace("user's", "") +
                           reminders.EXAMPLES + reminders.REPEAT_EXAMPLES):  # fmt: skip
        assert parse_repeat(text) or when(text)


def days_of(found: reminders.Repeat, start: datetime, times: int) -> list[datetime]:
    """The next times it is due after start, each counted from the last."""
    due = [start]
    for _ in range(times):
        due.append(found.after(due[-1], NEW_YORK))
    return due[1:]


@needs_zones
def test_a_repeat_keeps_its_time_of_day_when_the_clocks_change() -> None:
    back = days_of(repeat("every day at 9"), ny(2026, 10, 30, 12, 0), 3)
    assert [wall(d) for d in back] == [(10, 31, 9, 0), (11, 1, 9, 0), (11, 2, 9, 0)]
    assert [d.utcoffset() for d in back] == [timedelta(hours=n) for n in (-4, -5, -5)]
    forward = days_of(repeat("every day at 9"), ny(2026, 3, 6, 12, 0), 3)
    assert [wall(d) for d in forward] == [(3, 7, 9, 0), (3, 8, 9, 0), (3, 9, 9, 0)]
    # 02:30 does not come on 8 March, so it is 03:30 there and 02:30 again after.
    skipped = days_of(repeat("every day at 2:30am"), ny(2026, 3, 6, 12, 0), 3)
    assert [wall(d) for d in skipped] == [(3, 7, 2, 30), (3, 8, 3, 30), (3, 9, 2, 30)]
    # 01:30 comes twice on 1 November: only the first counts.
    twice = days_of(repeat("every day at 1:30am"), ny(2026, 10, 31, 12, 0), 2)
    assert [wall(d) for d in twice] == [(11, 1, 1, 30), (11, 2, 1, 30)]
    assert twice[0].utcoffset() == timedelta(hours=-4)


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="the zone cannot be set")
def test_a_repeat_keeps_its_time_of_day_in_the_systems_own_zone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        with monkeypatch.context() as patched:
            # The rules are in the name, so that it needs no time zone data.
            patched.setenv("TZ", "EST5EDT,M3.2.0,M11.1.0")
            time.tzset()
            at = datetime(2026, 3, 7, 12, 0).astimezone()
            gap = repeat("every day at 2:30am").after(at)
            assert wall(gap) == (3, 8, 3, 30)
            assert gap.utcoffset() == timedelta(hours=-4)
            assert wall(repeat("every day at 2:30am").after(gap)) == (3, 9, 2, 30)
            assert wall(repeat("every day at 9").after(at)) == (3, 8, 9, 0)
    finally:
        time.tzset()


# Wednesday 9 December 2026, 17:00, for a repeat first due on Thursday at 9:00.
SET = AT - timedelta(hours=17)
NINE = AT - timedelta(hours=1)
DAY = timedelta(days=1)


def set_repeat(path: Path, text: str = "every weekday at 9") -> reminders.Reminder:
    found = repeat(text)
    return reminders.add(
        path, "standup", found.after(SET, AT.tzinfo), text, SET, found
    )  # fmt: skip


@pytest.fixture
def path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(reminders, "now", lambda: AT)
    monkeypatch.setattr(reminders, "zone", lambda: AT.tzinfo)
    return tmp_path / "reminders.json"


def entries(path: Path) -> list[dict[str, object]]:
    found: list[dict[str, object]] = json.loads(path.read_text("utf-8"))["reminders"]
    return found


def test_a_delivered_repeat_is_set_again_under_its_number(path: Path) -> None:
    made = set_repeat(path)
    [entry] = entries(path)
    assert entry == {
        "id": 1, "text": "standup", "due": "2026-12-10T09:00:00-05:00",
        "asked": "every weekday at 9", "set": "2026-12-09T17:00:00-05:00",
        "repeat": {"days": ["mon", "tue", "wed", "thu", "fri"], "at": "09:00"},
    }  # fmt: skip
    assert reminders.pending(path) == [made]
    assert reminders.take_due(path, NINE - timedelta(seconds=1)) == []
    # Thursday's, then Friday's, then Monday's.
    for day in (0, 1, 4):
        at = NINE + day * DAY
        [taken] = reminders.take_due(path, at + timedelta(seconds=1))
        assert (taken.id, taken.due) == (1, at)
        assert reminders.announcement(taken, at) == "standup"
        assert reminders.take_due(path, at + timedelta(seconds=1)) == []
    assert entries(path) == [{**entry, "due": "2026-12-15T09:00:00-05:00"}]
    assert json.loads(path.read_text("utf-8"))["version"] == 1
    assert reminders.cancel(path, 1) is not None
    assert reminders.take_due(path, AT + 30 * DAY) == [] == entries(path)


def test_times_missed_are_one_late_reminder(path: Path) -> None:
    set_repeat(path)
    # Off from Wednesday evening to 14:00 on Tuesday: four times passed.
    at = NINE + 5 * DAY + timedelta(hours=5)
    [late] = reminders.take_due(path, at)
    assert reminders.announcement(late, at) == "standup (due Tue 15 Dec, 09:00)"
    assert reminders.take_due(path, at) == []
    assert [r.due for r in reminders.pending(path)] == [NINE + 6 * DAY]


def test_a_repeat_on_time_after_missed_days_is_not_called_late(path: Path) -> None:
    set_repeat(path)
    at = NINE + DAY + timedelta(seconds=20)
    [taken] = reminders.take_due(path, at)
    assert reminders.announcement(taken, at) == "standup"


def test_a_clock_set_back_does_not_show_a_repeat_twice(path: Path) -> None:
    set_repeat(path)
    assert len(reminders.take_due(path, NINE + timedelta(seconds=1))) == 1
    for minutes in (-5, 0, 1):
        assert reminders.take_due(path, NINE + timedelta(minutes=minutes)) == []
    assert [r.due for r in reminders.pending(path)] == [NINE + DAY]


def test_a_session_and_the_watcher_at_once_deliver_a_repeat_once(path: Path) -> None:
    for _ in range(10):
        set_repeat(path)
    start = threading.Barrier(4)
    taken: list[int] = []
    errors: list[Exception] = []

    def deliver(watcher: bool) -> None:
        try:
            start.wait()
            taken.extend(r.id for r in reminders.take_due(path, NINE, watcher))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=deliver, args=(watcher,))
        for watcher in (True, False, True, False)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == [] and sorted(taken) == list(range(1, 11))
    left = reminders.pending(path)
    assert [(r.id, r.due) for r in left] == [(n, NINE + DAY) for n in range(1, 11)]


def test_a_repeat_given_back_is_shown_by_a_session_and_goes_on(path: Path) -> None:
    set_repeat(path)
    [entry] = entries(path)
    [taken] = reminders.take_due(path, NINE, watcher=True)
    reminders.give_back(path, taken)
    # The one entry, at the time that was not shown: not a second beside it.
    assert entries(path) == [{**entry, "unshown": True}]
    assert reminders.take_due(path, AT, watcher=True) == []
    assert reminders.next_for_watcher(path) == NINE + DAY
    [shown] = reminders.take_due(path, AT)
    assert reminders.announcement(shown, AT) == "standup (due Thu 10 Dec, 09:00)"
    assert entries(path) == [{**entry, "due": "2026-12-11T09:00:00-05:00"}]


def test_the_watcher_takes_a_repeat_again_at_its_next_time(path: Path) -> None:
    """One failed notification must not end a repeat for as long as no session
    is opened, and each failure must not leave one more to show."""
    set_repeat(path)
    for day in (0, 1, 4):
        at = NINE + day * DAY
        assert reminders.next_for_watcher(path) == at
        [taken] = reminders.take_due(path, at, watcher=True)
        assert taken.due == at
        reminders.give_back(path, taken)
        assert reminders.take_due(path, at, watcher=True) == []
    # A session shows the last one, and it goes on.
    assert [r.due for r in reminders.take_due(path, at)] == [at]
    assert [(r.due, r.unshown) for r in reminders.pending(path)] == [(at + DAY, False)]


def test_a_late_repeat_given_back_is_not_taken_again_at_once(path: Path) -> None:
    set_repeat(path)
    at = NINE + 5 * DAY + timedelta(hours=5)
    [taken] = reminders.take_due(path, at, watcher=True)
    reminders.give_back(path, taken)
    assert reminders.take_due(path, at, watcher=True) == []
    assert reminders.next_for_watcher(path) == NINE + 6 * DAY


def test_a_repeat_cancelled_while_it_was_shown_stays_cancelled(path: Path) -> None:
    set_repeat(path)
    [taken] = reminders.take_due(path, NINE, watcher=True)
    assert reminders.cancel(path, 1) is not None
    reminders.give_back(path, taken)
    assert entries(path) == []


@pytest.mark.parametrize("stop", [ConnectionError, KeyboardInterrupt])
def test_what_a_session_could_not_show_goes_back_as_it_was(
    path: Path, monkeypatch: pytest.MonkeyPatch, stop: type[BaseException]
) -> None:
    # As when an editor has gone before it was sent, or at Ctrl-C (#397).
    monkeypatch.setattr(reminders, "now", lambda: NINE)
    reminders.add(path, "tea", NINE - timedelta(minutes=1), "at 8:59", AT - DAY)
    set_repeat(path)
    before = entries(path)
    shown: list[str] = []

    def show(text: str) -> None:
        if text == "standup":
            raise stop("gone")
        shown.append(text)

    with pytest.raises(stop, match="gone"):
        reminders.show_due(path, show)
    assert shown == ["tea"]
    # Not marked for a session: the watcher can show it.
    assert entries(path) == before[1:]
    assert reminders.next_for_watcher(path) == NINE
    reminders.show_due(path, shown.append)
    assert shown == ["tea", "standup"]
    assert [r.due for r in reminders.pending(path)] == [NINE + DAY]


def test_one_that_cannot_go_back_is_named_and_keeps_out_no_other(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reminders, "now", lambda: AT)
    reminders.add(path, "first", NINE, "", NINE)
    daily = reminders.parse_repeat("every day at 9:00")
    reminders.add(path, "daily", NINE, "", NINE, daily)
    reminders.add(path, "second", NINE, "", NINE)
    give_back = reminders.give_back

    def fails_once(path: Path, reminder: reminders.Reminder, unshown: bool) -> None:
        if reminder.text != "second":
            raise reminders.ReminderFileError("the disk is full")
        give_back(path, reminder, unshown)

    def gone(text: str) -> None:
        raise ConnectionError

    monkeypatch.setattr(reminders, "give_back", fails_once)
    with pytest.raises(reminders.ReminderFileError) as error:
        reminders.show_due(path, gone)
    assert str(error.value) == (
        "reminder 1 (first) is lost: the disk is full; "
        "reminder 2 (daily) was not shown this time: the disk is full"
    )
    assert [r.text for r in reminders.pending(path)] == ["second", "daily"]


@pytest.mark.parametrize(
    "unknown",
    [
        "weekdays",
        {"every": "month", "day": 1, "at": "09:00"},
        {"days": ["thu"], "at": "09:00", "until": "2026-12-31"},
        {"days": ["thursday-ish"], "at": "09:00"},
        {"days": [], "at": "09:00"},
        {"days": ["thu"], "at": "25:00"},
        {"days": ["thu"], "at": 9},
        {"days": 3, "at": "09:00"},
    ],
)
def test_a_repeat_it_cannot_read_is_shown_once_and_kept(
    path: Path, unknown: object
) -> None:
    entry = {"id": 4, "text": "standup", "due": "2026-12-10T09:00:00-05:00",
             "repeat": unknown}  # fmt: skip
    path.write_text(json.dumps({"version": 1, "next": 5, "reminders": [entry]}))
    what = ", with a repeat this version of Hearth cannot read: standup"
    before = NINE - timedelta(minutes=5)
    assert list_reminders(reminders.pending(path), before) == (
        f"Reminders:\n4. Thu 10 Dec, 09:00 (in 5 minutes){what}"
    )
    [taken] = reminders.take_due(path, NINE)
    assert "cannot read its repeat" in reminders.announcement(taken, NINE)
    assert entries(path) == [{**entry, "shown": entry["due"]}]
    # Neither again, nor does the watcher wake for it.
    assert reminders.take_due(path, AT + 30 * DAY) == []
    assert reminders.take_due(path, AT + 30 * DAY, watcher=True) == []
    assert reminders.next_for_watcher(path) is None
    listed = list_reminders(reminders.pending(path), AT)
    assert listed == f"Reminders:\n4. Thu 10 Dec, 09:00 (shown){what}"
    assert reminders.cancel(path, 4) is not None and entries(path) == []


def test_the_tools_say_that_a_reminder_repeats(ctx: ToolContext) -> None:
    out = RemindTool().run({"when": "every weekday at 9", "text": "standup"}, ctx)
    assert out == (
        "Reminder 1 set for every weekday at 09:00, first on Fri 11 Dec, 09:00 "
        "(in 23 hours): standup"
    )
    [made] = reminders.pending(ctx.reminders_file)
    assert made.asked == "every weekday at 9"
    tool = RemindersTool()
    assert tool.run({}, ctx) == (
        "Reminders:\n1. Fri 11 Dec, 09:00 (in 23 hours), every weekday at 09:00: "
        "standup"
    )
    assert tool.run({"cancel": 1}, ctx) == (
        "Cancelled reminder 1, every weekday at 09:00: standup"
    )
    assert tool.run({}, ctx) == "No reminders are set."


def test_remind_refuses_a_repeat_it_cannot_do(ctx: ToolContext) -> None:
    with pytest.raises(ToolError, match="'every weekday at 9', 'every weekend at 10'"):
        RemindTool().run({"when": "every 2 hours", "text": "drink water"}, ctx)
    with pytest.raises(ToolError, match="gives no time of day"):
        RemindTool().run({"when": "every day", "text": "drink water"}, ctx)
    assert not ctx.reminders_file.exists()


def test_the_reply_says_why_a_repeat_names_another_day(
    ctx: ToolContext,
) -> None:
    def reply(when: str) -> str:
        return RemindTool().run({"when": when, "text": "bins"}, ctx)

    said = reply("every friday night at 1am")
    assert said.startswith(
        "Reminder 1 set for every Saturday at 01:00, first on Sat 12"
    )
    assert "after midnight" in said
    # The file holds nothing new, and what is read back is what was set.
    assert entries(ctx.reminders_file)[0]["repeat"] == {"days": ["sat"], "at": "01:00"}
    for same_day in ("every friday at 1am", "every night at 1am", "every monday at 9"):
        assert "after midnight" not in reply(same_day)
