"""A NUL in a reminder's text does not end the watcher (#500)."""

from __future__ import annotations

import io
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from hearth import cli, notify, reminders
from hearth.config import Settings

AT = datetime(2026, 12, 10, 10, 0, tzinfo=timezone(timedelta(hours=-5)))


def which(*present: str):
    return lambda name: f"/usr/bin/{name}" if name in present else None


def test_notify_takes_control_characters_out_of_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(notify, "system", lambda: "linux")
    monkeypatch.setattr(notify.shutil, "which", which("notify-send"))
    calls: list[list[str]] = []

    def run(argv: list[str]) -> subprocess.CompletedProcess[bytes]:
        assert not any("\x00" in part for part in argv)
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    assert notify.notify("take the pills\x00", run=run) is None
    assert notify.notify("call\x00the\x07 doctor", run=run) is None
    assert [argv[-1] for argv in calls] == ["take the pills", "call the doctor"]


def test_notify_reports_a_value_error_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(notify, "system", lambda: "linux")
    monkeypatch.setattr(notify.shutil, "which", which("notify-send"))

    def rejects(argv: list[str]) -> subprocess.CompletedProcess[bytes]:
        raise ValueError("embedded null byte")

    assert (
        notify.notify("take the pills", run=rejects)
        == "/usr/bin/notify-send failed: embedded null byte"
    )


def test_the_watcher_shows_a_text_with_a_nul_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A reminders.json written before this fix can hold a NUL. The watcher
    # shows that reminder without it, and the other reminder due at the same
    # time, instead of ending on ValueError.
    monkeypatch.setattr(reminders, "now", lambda: AT)
    monkeypatch.setattr(notify, "system", lambda: "linux")
    monkeypatch.setattr(notify.shutil, "which", which("notify-send"))
    home = tmp_path / "home"
    home.mkdir()
    path = home / "reminders.json"
    due = AT.isoformat()
    path.write_text(
        json.dumps({
            "version": 1,
            "next": 3,
            "reminders": [
                {"id": 1, "text": "take the pills\x00", "due": due,
                 "asked": "", "set": due},
                {"id": 2, "text": "water the plants", "due": due,
                 "asked": "", "set": due},
            ],
        }),
        encoding="utf-8",
    )  # fmt: skip
    settings = Settings(base_url="http://lemonade.test/v1", backend="lemonade",
                        home=home)  # fmt: skip
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    shown: list[str] = []

    def run(argv: list[str]) -> subprocess.CompletedProcess[bytes]:
        if any("\x00" in part for part in argv):
            raise ValueError("embedded null byte")
        shown.append(argv[-1])
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    def show(text: str) -> str | None:
        return notify.notify(text, run=run)

    assert (
        cli.watch_reminders(settings, ui, show=show, sleep=lambda s: None, rounds=1)
        == 0
    )
    assert shown == ["take the pills", "water the plants"]
    assert isinstance(ui.out, io.StringIO)
    assert "Could not show" not in ui.out.getvalue()
    assert reminders.pending(path) == []
