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

A reminder goes away once it is delivered. Repeats ("every weekday at 9") can
come later as a "repeat" key: entries keep keys this version does not know.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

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
    "'in 20 minutes', 'at 15:00', 'at 3pm', 'tomorrow 9am', 'friday 14:30' or "
    "'2026-12-24 18:00'"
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
_FILLER = {"at", "on", "in", "the", "this", "of", "by", "for", "around", "o'clock"}

_DAY_WORDS = re.compile(
    r"\b(?:(?P<after>day after tomorrow)|(?P<tomorrow>tomorrow|tmrw|tmr)|"
    r"(?P<today>today|tonight)|(?P<next>next\s+)?(?P<weekday>" + _WEEKDAY + r")|"
    r"(?P<iso>\d{4})-(?P<iso_month>\d{1,2})-(?P<iso_day>\d{1,2})|"
    r"(?P<month>" + _MONTH + r")\.?\s+(?P<month_day>\d{1,2})" + _ORDINAL + r"|"
    r"(?P<day_month>\d{1,2})" + _ORDINAL + r"\s+(?:of\s+)?(?P<month2>" + _MONTH
    + r"))\b"
)  # fmt: skip
_PART_OF_DAY = re.compile(r"\b(?:tonight|morning|afternoon|evening|night)\b")
_CLOCK = re.compile(
    r"(?<![\w:])(?:(?P<noon>noon|midday)|(?P<midnight>midnight)|"
    r"(?P<hour>\d{1,2})(?:[:.h](?P<minute>\d{2}))?\s*(?P<half>am|pm)?)(?![\w:])"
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
    if (offset := _relative(words)) is not None:
        days, seconds = offset
        if not days and not seconds:
            raise TimeError(f"{text.strip()} is no time from now.")
        start = at
        if days:  # the same time of day, whatever a clock change does in between
            wall = local_now.replace(tzinfo=None) + timedelta(days=days)
            start = _localize(wall, zone)
        return _in_zone(_utc(start) + timedelta(seconds=seconds), zone)
    return _absolute(words, text.strip(), local_now, zone)


def _normal(text: str) -> str:
    words = text.lower().replace("a.m.", "am").replace("p.m.", "pm")
    words = re.sub(r"[,;!?]", " ", words).strip().rstrip(".")
    words = re.sub(r"^remind me\s+", "", " ".join(words.split()))
    return words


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


def _relative(words: str) -> tuple[int, float] | None:
    """Whole days and seconds, for "in 1 hour 30 minutes", "2 days", "20m"."""
    body = re.sub(r"^in\s+", "", words)
    body = re.sub(r"\s+from now$", "", body)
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
    part_match = _PART_OF_DAY.search(rest)
    part = part_match[0] if part_match else None
    if day_match and day_match["today"] == "tonight":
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
    if not day_match:
        # The next time the clock shows one of the hours: today, or tomorrow.
        for day in (today, today + timedelta(days=1)):
            for hour, minute in hours:
                found = _localize(_on(day, hour, minute), zone)
                if _utc(found) > _utc(local_now):
                    return found
        raise unreadable  # cannot happen: tomorrow is always ahead
    [(hour, minute)] = hours
    if local_now.hour < SMALL_HOURS_END and day_match["tomorrow"]:
        # Not yet gone to bed: at 00:30, "tomorrow at 9" is in eight and a
        # half hours, not in a day and a half. The reply says which day.
        today -= timedelta(days=1)
    day, may_roll = _day(day_match, today, original)
    found = _localize(_on(day, hour, minute), zone)
    passed = _utc(found) <= _utc(local_now)
    if passed and may_roll == "week":
        found = _localize(_on(day + timedelta(days=7), hour, minute), zone)
    elif passed and may_roll == "year":
        found = _localize(_on(_next_year(day), hour, minute), zone)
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
        try:
            return date(today.year, month, day), "year"
        except ValueError:  # 29 February, in a year without one
            return date(today.year + 1, month, day), ""
    except ValueError as exc:
        raise TimeError(f"{original} is not a date: {exc}.") from exc


def _next_year(day: date) -> date:
    try:
        return day.replace(year=day.year + 1)
    except ValueError:
        return day.replace(year=day.year + 4)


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
            return cls(int(entry["id"]), str(entry["text"]), due,
                       str(entry.get("asked", "")),
                       entry.get("unshown") is True, dict(entry))  # fmt: skip
        except (KeyError, TypeError, ValueError, AttributeError):
            return None


def _read(path: Path) -> dict[str, Any]:
    raw = ""
    for attempt in range(20):
        try:
            raw = path.read_text(encoding="utf-8")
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
        data = json.loads(raw) if raw.strip() else {}
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ReminderFileError(
            f"{path} is not valid JSON ({exc}), so Hearth has left it as it is. "
            "Fix it in an editor, or delete it to start again."
        ) from exc
    if not isinstance(data, dict):
        raise ReminderFileError(f"{path} does not hold a JSON object.")
    if not isinstance(data.get("reminders"), list):
        data["reminders"] = []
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
def _locked(path: Path) -> Iterator[None]:
    """Hold reminders.lock while the file is read and written back."""
    lock = path.with_name(path.stem + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + LOCK_WAIT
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
                raise ReminderFileError(
                    f"{lock} has been held for over {LOCK_WAIT:g} seconds. If no "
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
        lock.unlink(missing_ok=True)


def _change(path: Path, change: Callable[[dict[str, Any]], Any]) -> Any:
    try:
        with _locked(path):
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


def add(path: Path, text: str, due: datetime, asked: str, at: datetime) -> Reminder:
    def change(data: dict[str, Any]) -> Reminder:
        used = [r.id for r in map(Reminder.read, data["reminders"]) if r]
        number = max([int(data.get("next", 1)), *(n + 1 for n in used)])
        data["next"] = number + 1
        data["reminders"].append({
            "id": number, "text": text, "due": due.isoformat(timespec="seconds"),
            "asked": asked, "set": at.isoformat(timespec="seconds"),
        })  # fmt: skip
        return Reminder(number, text, due, asked)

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
    """

    def wanted(r: Reminder | None) -> bool:
        return bool(r and _utc(r.due) <= _utc(at) and not (watcher and r.unshown))

    if not path.exists() or not any(wanted(r) for r in pending(path)):
        return []  # nothing to take: leave the file and the lock alone

    def change(data: dict[str, Any]) -> list[Reminder]:
        due: list[Reminder] = []
        kept: list[Any] = []
        for entry in data["reminders"]:
            found = Reminder.read(entry)
            if found and wanted(found):
                due.append(found)
            else:
                kept.append(entry)
        data["reminders"] = kept
        return sorted(due, key=lambda r: (_utc(r.due), r.id))

    result: list[Reminder] = _change(path, change)
    return result


def give_back(path: Path, reminder: Reminder) -> None:
    """Put back a reminder the watcher took but could not show, so that the
    next session shows it. The watcher does not take it again."""

    # As the file held it, so that keys such as "set", and any this version
    # does not know, are kept.
    entry = reminder.entry or {
        "id": reminder.id, "text": reminder.text,
        "due": reminder.due.isoformat(timespec="seconds"), "asked": reminder.asked,
    }  # fmt: skip

    def change(data: dict[str, Any]) -> None:
        data["reminders"].append({**entry, "unshown": True})

    _change(path, change)


def announcement(reminder: Reminder, at: datetime) -> str:
    """What a delivered reminder says: its text, and when it was due if that
    was a while ago."""
    if _utc(at) - _utc(reminder.due) > timedelta(minutes=2):
        return f"{reminder.text} (due {describe(reminder.due)})"
    return reminder.text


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
