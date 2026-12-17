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
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from hearth import notify, reminders
from hearth.permissions import PermissionPolicy
from hearth.reminders import TimeError, parse_when
from hearth.tools import RemindersTool, RemindTool, ToolContext, ToolError

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    NEW_YORK = ZoneInfo("America/New_York")
except (ImportError, ZoneInfoNotFoundError):  # Windows without tzdata
    NEW_YORK = None  # type: ignore[assignment]

needs_zones = pytest.mark.skipif(NEW_YORK is None, reason="no time zone data")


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


def test_announcement_says_when_a_missed_reminder_was_due() -> None:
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


def test_remind_errors_tell_the_model_how_to_say_it(ctx: ToolContext) -> None:
    with pytest.raises(ToolError, match="'in 20 minutes', 'at 15:00'"):
        RemindTool().run({"when": "soonish", "text": "tea"}, ctx)
    with pytest.raises(ToolError, match="already passed"):
        RemindTool().run({"when": "today 9am", "text": "tea"}, ctx)
    with pytest.raises(ToolError, match="text is empty"):
        RemindTool().run({"when": "in 5 minutes", "text": " "}, ctx)
    assert not ctx.reminders_file.exists()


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

    def confirm(tool, args) -> str:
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
