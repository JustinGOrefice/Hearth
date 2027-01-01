"""Reminders and timers, kept in ~/.hearth/reminders.json (#166).

The `remind` tool saves one; a session shows those that came due, and so does
`hearth reminders --watch`, as a desktop notification, while Hearth is closed.

The model passes the user's own words for the time ("in 20 minutes", "at
15:00", "tomorrow 9am", "friday 14:30") and Hearth works the time out against
the local clock. The system prompt gives the date but not the time, so that a
repeated prompt can be reused, and a 4B model cannot be trusted with time
arithmetic anyway. The reply states the time Hearth understood, so that a
misreading shows.

The file is written by a session and by the watcher, perhaps at once, so every
change is made under a lock and saved by replacing the whole file.

    {"version": 1, "next": 3, "reminders": [
      {"id": 2, "text": "call the dentist", "due": "2026-12-10T15:00:00-05:00",
       "asked": "at 3pm", "set": "2026-12-10T09:12:31-05:00"}]}

A reminder goes away once it is delivered. One that repeats ("every weekday at
9") stays, with "due" moved on to the next time, and has one key more:

    "repeat": {"days": ["mon", "tue", "wed", "thu", "fri"], "at": "09:00"}

"at" is kept apart from "due" because a clock change can move one day's time:
02:30 is 03:30 on the night the clocks go forward, and 02:30 again the day
after. Entries keep keys this version does not know, and one whose "repeat" it
cannot read is shown once and stays in the file, marked "shown".
"""

from __future__ import annotations

import json
import os
import re
import time
from calendar import isleap
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone, tzinfo
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

from .config import decode_text

T = TypeVar("T")

VERSION = 1
FILE_NAME = "reminders.json"
WATCH_FILE = "watch.json"
# How long the watcher sleeps at most before it reads the file again, for
# reminders a session has added since. A watcher that last wrote its
# heartbeat longer ago than WATCH_STALE is taken to have stopped.
WATCH_SLEEP = 30.0
WATCH_STALE = 90.0
# Before this hour, "tomorrow" is the day that has just begun.
SMALL_HOURS_END = 4
# A lock older than this was left by a process that died while holding it.
LOCK_STALE = 30.0
LOCK_WAIT = 10.0
WINDOWS = os.name == "nt"

EXAMPLES = (
    "'in 20 minutes', 'at 15:00', 'at 3pm', 'tomorrow 9am', 'friday 14:30', "
    "'2026-12-24 18:00' or 'every weekday at 9'"
)
REPEAT_EXAMPLES = (
    "'every day at 8am', 'every weekday at 9', 'every weekend at 10' or "
    "'every monday and thursday at 6pm'"
)


class TimeError(ValueError):
    """The words for a time could not be read, or name a time that has passed."""


class ReminderFileError(Exception):
    """reminders.json cannot be read or written."""


def now() -> datetime:
    """The time now, in the local time zone. Tests replace it."""
    return datetime.now().astimezone()


def zone() -> tzinfo | None:
    """The time zone clock times are read in: the system's own (None). Tests
    replace it."""
    return None


def _utc(moment: datetime) -> datetime:
    """Python compares and subtracts two times of the same zone by their clock
    alone, as if no clock change came between; in UTC it cannot."""
    return moment.astimezone(timezone.utc)


# -- reading a time --------------------------------------------------------------

_NUMBER_WORDS = {
    word: n
    for n, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
_NUMBER_WORDS.update({"a": 1, "an": 1, "thirty": 30, "forty": 40, "fifty": 50,
                      "sixty": 60, "ninety": 90})  # fmt: skip
_UNIT_SECONDS = {
    **dict.fromkeys(["s", "sec", "secs", "second", "seconds"], 1),
    **dict.fromkeys(["m", "min", "mins", "minute", "minutes"], 60),
    **dict.fromkeys(["h", "hr", "hrs", "hour", "hours"], 3600),
    **dict.fromkeys(["d", "day", "days"], 86400),
    **dict.fromkeys(["w", "wk", "wks", "week", "weeks"], 7 * 86400),
}
_UNIT = "|".join(sorted(_UNIT_SECONDS, key=len, reverse=True))
_AMOUNT = r"\d+(?:\.\d+)?|" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True))
_PART = re.compile(
    rf"\s*(?:,|and)?\s*(?:half\s+an?\s+(?P<half>{_UNIT})|(?P<n>{_AMOUNT})\s*"
    rf"(?P<unit>{_UNIT})(?P<and_half>\s+and\s+a\s+half)?)(?![a-z])"
)
# The hours and minutes of "in 1h30" and "in 1:30".
_HOURS_MINUTES = re.compile(r"(\d{1,2})(?::|\s*h\s*)([0-5]\d)")

_WEEKDAYS = {
    **dict.fromkeys(["mon", "monday"], 0),
    **dict.fromkeys(["tue", "tues", "tuesday"], 1),
    **dict.fromkeys(["wed", "weds", "wednesday"], 2),
    **dict.fromkeys(["thu", "thur", "thurs", "thursday"], 3),
    **dict.fromkeys(["fri", "friday"], 4),
    **dict.fromkeys(["sat", "saturday"], 5),
    **dict.fromkeys(["sun", "sunday"], 6),
}
_MONTHS = {
    name: n
    for n, names in enumerate(
        [("jan", "january"), ("feb", "february"), ("mar", "march"),
         ("apr", "april"), ("may",), ("jun", "june"), ("jul", "july"),
         ("aug", "august"), ("sep", "sept", "september"), ("oct", "october"),
         ("nov", "november"), ("dec", "december")],
        1,
    )
    for name in names
}  # fmt: skip
_WEEKDAY = "|".join(sorted(_WEEKDAYS, key=len, reverse=True))
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ORDINAL = r"(?:st|nd|rd|th)?"

# The hour a part of the day stands for, and whether "at 7" in it is 19:00.
_PARTS_OF_DAY = {
    "morning": (9, False),
    "afternoon": (15, True),
    "evening": (18, True),
    "night": (20, True),
    "tonight": (20, True),
}
# Parts that go on after midnight, up to 4:59 of the next day.
_GOES_ON = {"evening", "night", "tonight"}
# Hours that _hours reads as noon or later in the afternoon, also at night.
_NOT_AT_NIGHT = {"12", "1", "2", "3", "4"}
_FILLER = {"at", "on", "in", "the", "this", "of", "by", "for", "around", "o'clock"}

_DAY_WORDS = re.compile(
    r"\b(?:(?P<after>day after tomorrow)|(?P<tomorrow>tomorrow|tmrw|tmr)|"
    r"(?P<today>today|tonight)|(?P<next>next\s+)?(?P<weekday>" + _WEEKDAY + r")|"
    r"(?P<iso>\d{4})-(?P<iso_month>\d{1,2})-(?P<iso_day>\d{1,2})|"
    r"(?P<month>" + _MONTH + r")\.?\s+(?P<month_day>\d{1,2})" + _ORDINAL + r"|"
    # Not the minutes of "18:30 dec 24".
    r"(?<!\d[:.])(?P<day_month>\d{1,2})" + _ORDINAL + r"\s+(?:of\s+)?(?P<month2>" + _MONTH
    + r"))\b"
)  # fmt: skip
_PART_OF_DAY = re.compile(r"\b(?:tonight|morning|afternoon|evening|night)\b")
_CLOCK = re.compile(
    r"(?<![\w:])(?:(?:12(?::00)?\s+)?(?:(?P<noon>noon|midday)|(?P<midnight>midnight))|"
    r"(?P<hour>\d{1,2})(?:[:.h](?P<minute>\d{2}))?\s*(?P<half>am|pm)?)(?![\w:])"
)

# "1 in the morning" is 1am, also in "tonight at 1 in the morning".
_IN_THE_MORNING = re.compile(
    r"(?<![\w:.])((?P<hour>0?[1-9]|1[0-2])(?:[:.h][0-5]\d)?)(?:\s*o'clock)?"
    r"(?: ,)?\s+in the morning\b"
)
# Two times of the day, one of which would be lost: "at 4 in the morning, in the
# evening". parse_when reads no "and", and parse_repeat looks at it by itself.
_TWO_TIMES = re.compile(
    r"\bin the morning\s+(?:(?:at|in|the|,)\s+)*(?:afternoon|evening|night)\b"
)
# "in 1h30 tonight": a duration, and a word for the time it ends at.
_SAID_DAY = r"today|tonight|this evening"
_IN_AND_DAY = re.compile(
    rf"(?:(?P<before>{_SAID_DAY})\s+)?(?P<offset>in\s.+?)(?:\s+(?P<after>{_SAID_DAY}))?"
)


def parse_when(text: str, at: datetime, zone: tzinfo | None = None) -> datetime:
    """The time that text names, seen from the moment at.

    zone: the time zone to read clock times in; the system's own when None.
    Raises TimeError for words it cannot read and for a time that has passed.
    A clock time with no day is the next time the clock shows it: "at 9" is
    21:00 when it is 10:00, and "at 15:00" is tomorrow once 15:00 has passed.
    """
    words = _normal(text)
    if not words:
        raise TimeError(f"no time was given. Give it as {EXAMPLES}.")
    local_now = at.astimezone(zone) if zone else at.astimezone()
    if (found := _iso(text.strip(), zone)) is not None:
        if _utc(found) <= _utc(at):
            raise TimeError(f"{text.strip()} has already passed.")
        return found
    in_day = _IN_AND_DAY.fullmatch(words)
    offset = _relative(in_day["offset"] if in_day else words, text.strip())
    if offset is not None:
        days, seconds = offset
        if not days and not seconds:
            raise TimeError(f"{text.strip()} is no time from now.")
        start = at
        if days:  # the same time of day, whatever a clock change does in between
            wall = local_now.replace(tzinfo=None) + timedelta(days=days)
            start = _localize(wall, zone)
        found = _in_zone(_utc(start) + timedelta(seconds=seconds), zone)
        said = in_day and (in_day["before"] or in_day["after"])
        if said and not _is_in(said, found, local_now):
            raise TimeError(
                f"{text.strip()!r} is not clear: that long from now is "
                f"{describe(found)}, which is not {said}. Ask the user which is meant."
            )
        return found
    return _absolute(words, text.strip(), local_now, zone)


def _is_in(said: str, found: datetime, local_now: datetime) -> bool:
    """Whether found is today, or tonight. A night ends at 4:59, and its evening
    begins at 17:00. Today goes on as far too, and has all times of its date."""
    if said == "today" and found.date() == local_now.date():
        return True
    ends = timedelta(hours=SMALL_HOURS_END + 1)
    moved, today = found - ends, (local_now - ends).date()
    return moved.date() == today and (said == "today" or moved.hour >= 12)


def _normal(text: str, comma: str = " ") -> str:
    words = text.lower().replace("a.m.", "am").replace("p.m.", "pm")
    words = re.sub(r"[,;!?]", comma, words).strip(" ,\t\r\n").rstrip(".")
    words = re.sub(r"^remind me\s+", "", " ".join(words.split()))
    return words


def _morning_as_am(rest: str, words: str) -> str:
    """rest, which is words or what is left of them, with "1 in the morning" as
    "1am". Not beside another part of the day, unless the time is in the night
    that it names: "friday night at 5 in the morning" cannot be read, and "at 8
    in the morning and evening" is two times."""
    found = _IN_THE_MORNING.search(rest)
    if not found:
        return rest
    besides = {*_PART_OF_DAY.findall(_IN_THE_MORNING.sub(" ", words))} - {"morning"}
    in_the_night = int(found["hour"]) % 12 <= SMALL_HOURS_END
    if besides and (not in_the_night or besides - _GOES_ON or _TWO_TIMES.search(words)):
        return rest
    return _IN_THE_MORNING.sub(r"\1am", rest)


def _iso(text: str, zone: tzinfo | None) -> datetime | None:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}[Tt ]\d{1,2}:\d{2}\S*", text):
        return None
    # fromisoformat takes only a two-digit hour; 9:00 here is 09:00.
    text = re.sub(r"([Tt ])(\d):", r"\g<1>0\2:", text)
    try:
        found = datetime.fromisoformat(text)
    except ValueError as exc:
        raise TimeError(f"{text} is not a time: {exc}.") from exc
    if found.tzinfo is None:
        return _localize(found, zone)
    return _in_zone(found, zone)


def _relative(words: str, original: str) -> tuple[int, float] | None:
    """Whole days and seconds, for "in 1 hour 30 minutes", "2 days", "20m"."""
    body = re.sub(r"^in\s+", "", words)
    body = re.sub(r"\s+from now$", "", body)
    if body != words:
        # With these words a number is never a time of day: "in 1h30" was read
        # as 01:30, and "in 5" as 17:00 (#392).
        if found := _HOURS_MINUTES.fullmatch(body):
            return 0, int(found[1]) * 3600 + int(found[2]) * 60
        if re.fullmatch(_AMOUNT, body):
            raise TimeError(
                f"{original!r} has no unit. Ask the user if it is minutes or hours, "
                "then give it as in 'in 20 minutes' or 'in 2 hours'."
            )
    days, seconds, place = 0, 0.0, 0
    while place < len(body):
        part = _PART.match(body, place)
        if not part:
            return None
        place = part.end()
        unit = part["half"] or part["unit"]
        if part["half"]:
            amount = 0.5
        else:
            given = part["n"]
            amount = float(_NUMBER_WORDS.get(given, 0) if given in _NUMBER_WORDS
                           else given)  # fmt: skip
            if part["and_half"]:
                amount += 0.5
        size = _UNIT_SECONDS[unit]
        if size >= 86400 and amount == int(amount):
            days += int(amount) * size // 86400
        else:
            seconds += amount * size
    return (days, seconds) if place else None


def _absolute(
    words: str, original: str, local_now: datetime, zone: tzinfo | None
) -> datetime:
    unreadable = TimeError(
        f"Hearth could not read {original!r} as a time. Give it as {EXAMPLES}."
    )
    rest = words
    day_match = _DAY_WORDS.search(rest)
    if day_match:
        rest = rest[: day_match.start()] + " " + rest[day_match.end() :]
    rest = _morning_as_am(rest, words)
    part_match = _PART_OF_DAY.search(rest)
    part = part_match[0] if part_match else None
    if day_match and day_match["today"] == "tonight":
        if _IN_THE_MORNING.search(rest):
            raise unreadable  # "tonight at 8 in the morning"
        part = "tonight"
    if part_match:
        rest = rest[: part_match.start()] + " " + rest[part_match.end() :]
    clock = _CLOCK.search(rest)
    if clock:
        rest = rest[: clock.start()] + " " + rest[clock.end() :]
    if any(word not in _FILLER for word in rest.split()):
        raise unreadable
    if not (day_match or part or clock):
        raise unreadable
    today = local_now.date()
    hours = _hours(clock, part, bool(day_match), original)
    if part in _GOES_ON:
        _ask_am_or_pm(clock, original, "tonight at 12am")
    if not day_match:
        # The next time the clock shows one of the hours: today, or tomorrow.
        for day in (today, today + timedelta(days=1)):
            for hour, minute in hours:
                found = _localize(_on(day, hour, minute), zone)
                if _utc(found) > _utc(local_now):
                    return found
        raise unreadable  # cannot happen: tomorrow is always ahead
    [(hour, minute)] = hours
    # The midnight that began today has always passed: the one that ends it is meant.
    ends_today = bool(day_match["today"] and clock and clock["midnight"])
    late = _is_late(part, hour) or ends_today

    def on(day: date) -> datetime:
        return _localize(_on(day, hour, minute) + timedelta(days=late), zone)

    if local_now.hour < SMALL_HOURS_END and day_match["tomorrow"]:
        # Not yet gone to bed: at 00:30, "tomorrow at 9" is in eight and a
        # half hours, not in a day and a half. The reply says which day.
        today -= timedelta(days=1)
    day, may_roll = _day(day_match, today, original)
    last_evening = today - timedelta(days=1)
    # Only if late: a time before midnight is one of the evening to come,
    # also where a clock change has moved last evening's past midnight.
    goes_on = late and _day(day_match, last_evening, original)[0] == last_evening
    if goes_on and _utc(on(last_evening)) > _utc(local_now):
        # At 00:30, "tonight at 1am" is in half an hour. "tonight at 12am" is
        # not refused as passed then: it is the midnight still to come, at the
        # end of the evening that "tonight at 8" means.
        day = last_evening
    found = on(day)
    passed = _utc(found) <= _utc(local_now)
    if passed and may_roll == "week":
        found = on(day + timedelta(days=7))
    elif passed and may_roll == "year":
        found = on(_from_year(day.year + 1, day.month, day.day))
    if _utc(found) <= _utc(local_now):
        raise TimeError(f"{original} has already passed ({describe(found)}).")
    return found


def _hours(
    clock: re.Match[str] | None, part: str | None, has_day: bool, original: str
) -> list[tuple[int, int]]:
    """The clock times meant, in the order to try them; more than one only
    when no day is given and "at 9" may be 09:00 or 21:00."""
    if clock is None:
        hour = _PARTS_OF_DAY[part][0] if part else 9
        return [(hour, 0)]
    if clock["noon"]:
        return [(12, 0)]
    if clock["midnight"]:
        return [(0, 0)]
    hour, minute = int(clock["hour"]), int(clock["minute"] or 0)
    if minute > 59 or hour > 23 or (clock["half"] and not 1 <= hour <= 12):
        raise TimeError(f"{original} is not a time of day.")
    if clock["half"]:
        return [(hour % 12 + (12 if clock["half"] == "pm" else 0), minute)]
    if hour == 0 or hour > 12 or clock["hour"].startswith("0"):
        return [(hour, minute)]  # a 24-hour clock
    if part:
        later = _PARTS_OF_DAY[part][1] and hour < 12
        return [(hour + 12 if later else hour, minute)]
    if has_day:
        # "tomorrow at 3" is 15:00: few set a reminder for 03:00 that way.
        return [(hour + 12 if hour < 7 else hour, minute)]
    return [(hour, minute), ((hour + 12) % 24, minute)]


def _is_late(part: str | None, hour: int) -> bool:
    """Whether the time is on the day after the one named. A night starts on
    the evening of its day, so "friday night at 1am" is on Saturday (#392). As
    far as 4:59, which _ask_am_or_pm asks about too."""
    return part in _GOES_ON and hour <= SMALL_HOURS_END


def _ask_am_or_pm(clock: re.Match[str] | None, original: str, example: str) -> None:
    """Refuse a night's "at 12" or "at 1": Hearth can do it once it knows which
    is meant. The answer goes into the same words: without "night" the time
    would be a day earlier."""
    if clock and not clock["half"] and clock["hour"] in _NOT_AT_NIGHT:
        raise TimeError(
            f"{original!r} is not clear. Ask the user if the time is am or pm, "
            f"then add it to the same words, as in {example!r}."
        )


def _day(found: re.Match[str], today: date, original: str) -> tuple[date, str]:
    """The day named, and how it moves on when its time has passed today:
    a weekday a week on, a day of a month a year on, any other not at all."""
    if found["after"]:
        return today + timedelta(days=2), ""
    if found["tomorrow"]:
        return today + timedelta(days=1), ""
    if found["today"]:
        return today, ""
    if found["weekday"]:
        ahead = (_WEEKDAYS[found["weekday"]] - today.weekday()) % 7
        if found["next"] and ahead == 0:
            return today + timedelta(days=7), ""
        return today + timedelta(days=ahead), "week"
    try:
        if found["iso"]:
            return date(int(found["iso"]), int(found["iso_month"]),
                        int(found["iso_day"])), ""  # fmt: skip
        month = _MONTHS[found["month"] or found["month2"]]
        day = int(found["month_day"] or found["day_month"])
        return _from_year(today.year, month, day), "year"
    except ValueError as exc:
        raise TimeError(f"{original} is not a date: {exc}.") from exc


def _from_year(year: int, month: int, day: int) -> date:
    """That day in the year, or in the next one that has it: 29 February is up
    to eight years on. ValueError for a day that no year has."""
    if (month, day) == (2, 29):
        year = next(y for y in range(year, year + 9) if isleap(y))
    return date(year, month, day)


def _on(day: date, hour: int, minute: int) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute)


def _localize(wall: datetime, zone: tzinfo | None) -> datetime:
    """A clock time in the zone. A time that a clock change skips, such as
    02:30 on the night clocks go forward, becomes the time an hour later."""
    if zone is None:
        return wall.astimezone()
    # Through UTC: astimezone to the zone a time already has changes nothing.
    return _utc(wall.replace(tzinfo=zone)).astimezone(zone)


def _in_zone(moment: datetime, zone: tzinfo | None) -> datetime:
    return moment.astimezone(zone) if zone else moment.astimezone()


# -- repeats ---------------------------------------------------------------------

_DAY_NAMES = (
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
)  # fmt: skip
_EVERY_DAY = frozenset(range(7))
_WORKING_DAYS = frozenset(range(5))
_WEEKEND = frozenset({5, 6})
# Words that ask for a repeat on their own, and the days they name.
_REPEATING_DAYS = {
    "everyday": _EVERY_DAY,
    "daily": _EVERY_DAY,
    "weekdays": _WORKING_DAYS,
    "weekends": _WEEKEND,
    **{f"{name.lower()}s": frozenset({n}) for n, name in enumerate(_DAY_NAMES)},
}
_REPEAT_DAYS = {
    **_REPEATING_DAYS,
    "day": _EVERY_DAY,
    "weekday": _WORKING_DAYS,
    "weekend": _WEEKEND,
    **{name: frozenset({n}) for name, n in _WEEKDAYS.items()},
}
_REPEAT_PARTS = _PARTS_OF_DAY.keys() - {"tonight"}
# The hours of a part of the day, for a clock time with a comma between the two.
# Any other is a second time: "every day at 8am, in the evening".
_PART_HOURS = {
    "morning": {*range(12)},
    "afternoon": {*range(12, 19)},
    "evening": {0, *range(16, 24)},
    "night": {*range(SMALL_HOURS_END + 1), *range(16, 24)},
}
_EVERY = {"every", "each"}
# Repeats Hearth does not do. Here so that the answer says which it does.
_OTHER_REPEATS = {
    "hourly", "nightly", "weekly", "biweekly", "fortnightly", "monthly",
    "quarterly", "yearly", "annually",
}  # fmt: skip
_ASKS_FOR_A_REPEAT = _EVERY | _REPEATING_DAYS.keys() | _OTHER_REPEATS


@dataclass(frozen=True)
class Repeat:
    """Days of the week, and the time of day on the local clock."""

    days: frozenset[int]  # Monday is 0
    hour: int
    minute: int
    # The days are each one after those the user named: "friday night at 1am"
    # is on Saturday. For the reply, and not kept in the file.
    day_after: bool = field(default=False, compare=False)

    def __str__(self) -> str:
        """every weekday at 09:00, or every Monday and Thursday at 18:00."""
        names = [_DAY_NAMES[day] for day in sorted(self.days)]
        if self.days == _EVERY_DAY:
            names = ["day"]
        elif self.days == _WORKING_DAYS:
            names = ["weekday"]
        listed = " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))
        return f"every {listed} at {self.hour:02}:{self.minute:02}"

    def after(self, moment: datetime, zone: tzinfo | None = None) -> datetime:
        """The first time it is due later than moment."""
        return next(t for t in self._times(moment, zone, 1) if _utc(t) > _utc(moment))

    def latest(self, moment: datetime, zone: tzinfo | None = None) -> datetime:
        """The last time it was due by moment."""
        return next(t for t in self._times(moment, zone, -1) if _utc(t) <= _utc(moment))

    def _times(
        self, moment: datetime, zone: tzinfo | None, step: int
    ) -> Iterator[datetime]:
        """Its times from the day of moment to the same day a week on, or a
        week back. Each is worked out from the clock, so that 9:00 stays 9:00
        when the clocks change; a time that comes twice that night is the
        first of the two."""
        today = _in_zone(moment, zone).date()
        for n in range(8):
            day = today + timedelta(days=n * step)
            if day.weekday() in self.days:
                yield _localize(_on(day, self.hour, self.minute), zone)

    def entry(self) -> dict[str, Any]:
        """What the file holds under "repeat"."""
        days = [_DAY_NAMES[day][:3].lower() for day in sorted(self.days)]
        return {"days": days, "at": f"{self.hour:02}:{self.minute:02}"}

    @classmethod
    def read(cls, entry: Any) -> Repeat | None:
        """The repeat the file holds; None for one this version cannot read.
        A key it does not know, such as an end date, makes it one: going on
        without it would remind on the wrong days."""
        try:
            if entry.keys() != {"days", "at"}:
                return None
            clock = datetime.strptime(entry["at"], "%H:%M")
            days = frozenset(_WEEKDAYS[day] for day in entry["days"])
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        return cls(days, clock.hour, clock.minute) if days else None


def parse_repeat(text: str) -> Repeat | None:
    """The repeat that text asks for; None when it asks for none, and is for
    parse_when to read.

    Raises TimeError for a repeat it cannot read, and for one with no time of
    day: "tomorrow" is 9:00, but a wrong guess here would come back every day.
    A part of the day is a time, as it is there: "every morning" is 9:00.
    """
    said = _normal(text, comma=" , ")
    words = _morning_as_am(said, said).split()
    if not _ASKS_FOR_A_REPEAT.intersection(words):
        return None
    original = text.strip()
    unreadable = TimeError(
        f"Hearth could not read {original!r} as a repeat. A reminder can repeat "
        f"on days of the week, at one time of day: {REPEAT_EXAMPLES}. For two "
        "times, set two reminders. Hourly, every other week, monthly and yearly "
        "do not work. If none of these fits, tell the user so."
    )
    named: list[frozenset[int]] = []
    parts: list[str] = []
    others: list[str] = []
    shape: list[str] = []  # a letter for each word, for _between
    places: list[int] = []  # where the others stand in it
    for word, following in zip(words, [*words[1:], ""], strict=True):
        if word in _EVERY:
            # Not "every other friday", "every 2 hours" or "every month".
            if following not in _REPEAT_DAYS and following not in _REPEAT_PARTS:
                raise unreadable
            shape.append("e")
        elif word in _REPEAT_DAYS:
            named.append(_REPEAT_DAYS[word])
            shape.append("d")
        elif word in _REPEAT_PARTS:
            parts.append(word)
            shape.append("p")
        elif word == ",":
            shape.append(",")
        else:
            others.append(word)
            places.append(len(shape))
            shape.append("&" if word == "and" else "")
    rest = " ".join(others)
    clock = _CLOCK.search(rest)
    if clock:
        if rest[: clock.start()].endswith("in "):
            raise unreadable  # "in 3 weekdays" is a day, not 15:00
        shape[places[rest[: clock.start()].count(" ")]] = "c"
        rest = rest[: clock.start()] + " " + rest[clock.end() :]
    # "every morning this weekend" is over on Sunday, so "this" is no filler here.
    if any(word == "this" or word not in {*_FILLER, "and"} for word in rest.split()):
        raise unreadable
    if len(parts) > 1 or (_EVERY_DAY in named and len(named) > 1):
        raise unreadable  # "daily on weekdays"
    if not clock and not parts:
        raise TimeError(
            f"{original!r} gives no time of day. Ask the user for one, then give "
            f"both, as in {REPEAT_EXAMPLES}."
        )
    part = parts[0] if parts else None
    between = _between("".join(shape))
    if between is None:
        raise unreadable
    [(hour, minute)] = _hours(clock, part, True, original)
    if part in _GOES_ON:
        _ask_am_or_pm(clock, original, "every night at 12am")
    if part and between and hour not in _PART_HOURS[part]:
        raise unreadable
    days = frozenset().union(*named) or _EVERY_DAY
    if days == _EVERY_DAY or not _is_late(part, hour):
        return Repeat(days, hour, minute)
    return Repeat(frozenset((day + 1) % 7 for day in days), hour, minute, True)


def _between(shape: str) -> str | None:
    """How a clock time and a part of the day stand to each other: None for two
    times, one of which would be lost (#473), "," for two unless the hour is one
    of that part of the day, "" for one time.

    shape has a letter for each word of a repeat: e every, d a day, c the clock
    time, p the part of the day, & and. An "and" between two days can join the
    days of one time, "at 6 every monday and thursday evening", or hide a second
    time, "8am on mondays and fridays in the evening": the hour tells.
    """
    found = re.search(r"c[^p]*p|p[^c]*c", shape)
    if not found:
        return ""
    span, day_before = found[0], "d" in shape[: found.start()]
    if re.search(r"(?<!d)&|&(?!d)", re.sub("[e,]", "", span)):
        return None
    if day_before and "d" in span:
        return None  # "mondays at 4am, fridays in the evening"
    # "every day at 4am, in the evening", "every day at 4am every evening"
    return (
        "," if re.search("[,&]", span) or (day_before and span.endswith("ep")) else ""
    )


def describe(due: datetime) -> str:
    """Wed 9 Dec, 15:00, on the local clock; with the year when it is not
    this one."""
    due = _in_zone(due, zone())
    year = f" {due.year}" if due.year != now().year else ""
    return f"{due:%a} {due.day} {due:%b}{year}, {due:%H:%M}"


def until(due: datetime, at: datetime) -> str:
    """How long from at to due, in words: "in 2 hours 5 minutes"."""
    seconds = round((_utc(due) - _utc(at)).total_seconds())
    if seconds < 60:
        return "in under a minute" if seconds > 0 else "now"
    minutes = (seconds + 30) // 60
    days, minutes = divmod(minutes, 24 * 60)
    hours, minutes = divmod(minutes, 60)
    units = [(days, "day"), (hours, "hour"), (minutes, "minute")]
    said = [f"{n} {unit}{'s' if n != 1 else ''}" for n, unit in units if n]
    return "in " + " ".join(said[:2])


# -- the file --------------------------------------------------------------------


@dataclass(frozen=True)
class Reminder:
    id: int
    text: str
    due: datetime
    asked: str = ""
    # The watcher took it but could not show it, and gave it back for the
    # next session to show.
    unshown: bool = False
    repeat: Repeat | None = None
    # It repeats in a way this version cannot read.
    unread_repeat: bool = False
    # The entry as the file held it, with any keys this version does not know.
    entry: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def read(cls, entry: Any) -> Reminder | None:
        """The reminder an entry of the file holds; None for one that a hand
        edit has broken, which is left in the file as it is."""
        try:
            due = datetime.fromisoformat(entry["due"])
            if due.tzinfo is None:
                due = due.astimezone()
            repeat = Repeat.read(entry.get("repeat"))
            return cls(int(entry["id"]), str(entry["text"]), due,
                       str(entry.get("asked", "")),
                       entry.get("unshown") is True, repeat,
                       repeat is None and entry.get("repeat") is not None,
                       dict(entry))  # fmt: skip
        except (KeyError, TypeError, ValueError, AttributeError):
            return None

    def next_show(self, watcher: bool = False) -> datetime | None:
        """When a session, or the watcher, is to show it; None for never.

        The watcher leaves one it has given back to a session, but only until
        a repeat's next time: a notification that failed once does not end it.
        """
        if self.unread_repeat and self.entry.get("shown") == self.entry["due"]:
            return None
        if watcher and self.unshown:
            return self.repeat.after(self.due, zone()) if self.repeat else None
        return self.due

    def left_by(self, at: datetime) -> dict[str, Any] | None:
        """The entry that stays in the file once this is taken at the moment
        at: a repeat's next time, counted from at, so that the times missed
        before it are not made up for one by one."""
        if self.repeat:
            entry = {**self.entry, "due": _stamp(self.repeat.after(at, zone()))}
            entry.pop("unshown", None)
            return entry
        if self.unread_repeat:
            return {**self.entry, "shown": self.entry["due"]}
        return None


def _stamp(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


def _read(path: Path) -> dict[str, Any]:
    raw = b""
    for attempt in range(20):
        try:
            raw = path.read_bytes()
            break
        except FileNotFoundError:
            return {"version": VERSION, "next": 1, "reminders": []}
        except PermissionError as exc:
            # Windows, while another process replaces the file.
            if attempt == 19:
                raise ReminderFileError(f"could not read {path}: {exc}") from exc
            time.sleep(0.05)
        except OSError as exc:
            raise ReminderFileError(
                f"could not read {path}: {exc.strerror or exc}"
            ) from exc
    try:
        text = decode_text(raw)
        data = json.loads(text) if text.strip() else {}
    except UnicodeDecodeError as exc:
        # Read outside this try, it ended a session with a traceback (#394).
        raise ReminderFileError(
            f"{path} is not saved as UTF-8, so Hearth has left it as it is. "
            "Open it in an editor and save it as UTF-8."
        ) from exc
    except json.JSONDecodeError as exc:
        raise ReminderFileError(
            f"{path} is not valid JSON ({exc}), so Hearth has left it as it is. "
            "Fix it in an editor, or delete it to start again."
        ) from exc
    if not isinstance(data, dict):
        raise ReminderFileError(f"{path} does not hold a JSON object.")
    # Keep the conversions used when saving and allocating reminder numbers,
    # but report unreadable values before a caller can change the file.
    for key, default in (("version", VERSION), ("next", 1)):
        try:
            int(data.get(key, default))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ReminderFileError(
                f'{path} has an unreadable "{key}", so Hearth has left it as it is. '
                "Fix it in an editor."
            ) from exc
    if "reminders" in data and not isinstance(data["reminders"], list):
        raise ReminderFileError(
            f'{path} does not hold a list in "reminders", so Hearth has left it as it is. '
            "Fix it in an editor."
        )
    data.setdefault("reminders", [])
    # An ordinary unreadable entry is still retained, as before. A recognized
    # reminder whose conversion overflows would otherwise crash pending(),
    # and writing around it would leave the unreadable file in place.
    for entry in data["reminders"]:
        try:
            found = Reminder.read(entry)
            if found is not None:
                _utc(found.due)
                _in_zone(found.due, zone())
        except (OverflowError, OSError) as exc:
            fields = entry if isinstance(entry, dict) else {}
            raise ReminderFileError(
                f"{path} has an out-of-range reminder value for {fields.get('text')!r} "
                f'with "due" {fields.get("due")!r}, so Hearth has left it as it is. '
                "Fix it in an editor."
            ) from exc
    return data


def _write(path: Path, data: dict[str, Any]) -> None:
    """Replace the file whole, so that a reader never sees half of it."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            # Windows refuses to replace a file another process has open.
            if attempt == 19:
                temporary.unlink(missing_ok=True)
                raise
            time.sleep(0.05)


@contextmanager
def locked(
    path: Path,
    error: Callable[[str], Exception] = ReminderFileError,
    wait: float | None = None,
) -> Iterator[None]:
    """Hold the file's lock, reminders.lock for reminders.json, while it is read
    and written back. `error` is raised if another process does not let go
    within `wait` seconds, or LOCK_WAIT."""
    wait = LOCK_WAIT if wait is None else wait
    lock = path.with_name(path.stem + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait
    while True:
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except PermissionError:
            # Windows will not make a file while one of the same name is still
            # being deleted, as the lock is for a moment when it is let go
            # while something else has it open. A folder Hearth may not write
            # in gives the same error, so that is let through at the deadline.
            if not WINDOWS or time.monotonic() > deadline:
                raise
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > LOCK_STALE:
                    lock.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise error(
                    f"{lock} has been held for over {wait:g} seconds. If no "
                    "other Hearth is running, delete it."
                ) from None
        time.sleep(0.02)
    try:
        try:
            os.write(handle, str(os.getpid()).encode())
        finally:
            # Also after a failed write, as on a full disk: Windows does not
            # delete a file that is open, so the lock would stay.
            os.close(handle)
        yield
    finally:
        # What the lock was for is done, so one that cannot be deleted is no
        # error. It is taken for left behind after LOCK_STALE seconds.
        with suppress(PermissionError):
            once_free(partial(lock.unlink, missing_ok=True))


def once_free(action: Callable[[], T]) -> T:
    """Windows does not read, replace or delete a file in the moment another
    process has it open: try for a second."""
    for _ in range(20 if WINDOWS else 0):
        try:
            return action()
        except PermissionError:
            time.sleep(0.05)
    return action()


def _change(path: Path, change: Callable[[dict[str, Any]], Any]) -> Any:
    try:
        with locked(path):
            data = _read(path)
            result = change(data)
            data["version"] = max(VERSION, int(data.get("version", VERSION)))
            _write(path, data)
            return result
    except OSError as exc:
        raise ReminderFileError(
            f"could not write {path}: {exc.strerror or exc}"
        ) from exc


def pending(path: Path) -> list[Reminder]:
    """Every reminder not yet delivered, the soonest first."""
    found = [Reminder.read(entry) for entry in _read(path)["reminders"]]
    return sorted((r for r in found if r), key=lambda r: (_utc(r.due), r.id))


def add(
    path: Path,
    text: str,
    due: datetime,
    asked: str,
    at: datetime,
    repeat: Repeat | None = None,
) -> Reminder:
    def change(data: dict[str, Any]) -> Reminder:
        used = [r.id for r in map(Reminder.read, data["reminders"]) if r]
        number = max([int(data.get("next", 1)), *(n + 1 for n in used)])
        data["next"] = number + 1
        data["reminders"].append({
            "id": number, "text": text, "due": _stamp(due),
            "asked": asked, "set": _stamp(at),
            **({"repeat": repeat.entry()} if repeat else {}),
        })  # fmt: skip
        return Reminder(number, text, due, asked, repeat=repeat)

    result: Reminder = _change(path, change)
    return result


def cancel(path: Path, number: int) -> Reminder | None:
    """Take reminder number out of the file; None when there is none."""

    def change(data: dict[str, Any]) -> Reminder | None:
        for i, entry in enumerate(data["reminders"]):
            found = Reminder.read(entry)
            if found and found.id == number:
                del data["reminders"][i]
                return found
        return None

    result: Reminder | None = _change(path, change)
    return result


def take_due(path: Path, at: datetime, watcher: bool = False) -> list[Reminder]:
    """Take the reminders due by at out of the file, to deliver them.

    A session and the watcher both call this, and what one takes the other
    no longer sees, so each reminder is delivered once. watcher: leave the
    reminders that the watcher has given back, for a session to show.

    A repeat is taken once, however many of its times have passed, as the
    last of them, and its next time is set in the same change to the file.
    """

    def wanted(r: Reminder | None) -> bool:
        show = r.next_show(watcher) if r else None
        return show is not None and _utc(show) <= _utc(at)

    if not path.exists() or not any(wanted(r) for r in pending(path)):
        return []  # nothing to take: leave the file and the lock alone

    def change(data: dict[str, Any]) -> list[Reminder]:
        due: list[Reminder] = []
        kept: list[Any] = []
        for entry in data["reminders"]:
            found = Reminder.read(entry)
            if not found or not wanted(found):
                kept.append(entry)
                continue
            if (left := found.left_by(at)) is not None:
                kept.append(left)
            if found.repeat:
                last = found.repeat.latest(at, zone())
                found = replace(found, due=max(found.due, last, key=_utc))
            due.append(found)
        data["reminders"] = kept
        return sorted(due, key=lambda r: (_utc(r.due), r.id))

    result: list[Reminder] = _change(path, change)
    return result


def show_due(path: Path, show: Callable[[str], None]) -> None:
    """Show the reminders that have come due, as a session does, and take them
    out of the file. One that show fails for goes back, with those after it:
    shown twice is better than lost."""
    at = now()
    due = take_due(path, at)
    try:
        while due:
            show(announcement(due[0], at))
            del due[0]
    except BaseException as stopped:
        kept_out: list[str] = []
        for reminder in due:
            try:
                give_back(path, reminder, unshown=False)
            except ReminderFileError as exc:
                # A repeat's next time is in the file already.
                lost = "was not shown this time" if reminder.repeat else "is lost"
                kept_out.append(
                    f"reminder {reminder.id} ({reminder.text}) {lost}: {exc}"
                )
        if kept_out:
            raise ReminderFileError("; ".join(kept_out)) from stopped
        raise


def give_back(path: Path, reminder: Reminder, unshown: bool = True) -> None:
    """Put back a reminder the watcher took but could not show, so that the
    next session shows it. The watcher does not take it again, unless unshown
    is False: then a session took it, and the watcher may be able to show it.

    A repeat is still in the file, at its next time: that entry goes back to
    the time not shown, so there is never a second one. When it is no longer
    there, the user cancelled it meanwhile, and it stays cancelled."""

    # As the file held it, so that keys such as "set", and any this version
    # does not know, are kept.
    entry = reminder.entry or {
        "id": reminder.id, "text": reminder.text,
        "due": _stamp(reminder.due), "asked": reminder.asked,
    }  # fmt: skip
    if unshown:
        entry = {**entry, "unshown": True}

    def change(data: dict[str, Any]) -> None:
        if not (reminder.repeat or reminder.unread_repeat):
            data["reminders"].append(entry)
            return
        for i, held in enumerate(data["reminders"]):
            found = Reminder.read(held)
            if found and found.id == reminder.id:
                data["reminders"][i] = {**entry, "due": _stamp(reminder.due)}
                return

    _change(path, change)


def announcement(reminder: Reminder, at: datetime) -> str:
    """What a delivered reminder says: its text, and when it was due if that
    was a while ago."""
    text = reminder.text
    if _utc(at) - _utc(reminder.due) > timedelta(minutes=2):
        text += f" (due {describe(reminder.due)})"
    if reminder.unread_repeat:
        text += " (this version of Hearth cannot read its repeat, so it shows once)"
    return text


def next_for_watcher(path: Path) -> datetime | None:
    """When the watcher has a reminder to show next."""
    shows = [r.next_show(watcher=True) for r in pending(path)]
    return min((show for show in shows if show), key=_utc, default=None)


# -- the watcher's heartbeat -------------------------------------------------------


def beat(home: Path, at: datetime) -> None:
    """Record that the watcher is running, for `hearth --doctor`."""
    home.mkdir(parents=True, exist_ok=True)
    data = {"pid": os.getpid(), "beat": at.isoformat(timespec="seconds")}
    _write(home / WATCH_FILE, data)


def watcher_running(home: Path, at: datetime) -> bool:
    try:
        data = json.loads((home / WATCH_FILE).read_text(encoding="utf-8"))
        last = datetime.fromisoformat(data["beat"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return abs((_utc(at) - _utc(last)).total_seconds()) <= WATCH_STALE


def stop_beating(home: Path) -> None:
    (home / WATCH_FILE).unlink(missing_ok=True)
