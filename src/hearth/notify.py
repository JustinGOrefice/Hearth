"""Desktop notifications, for `hearth reminders --watch` (#166).

Each system has its own way, and none needs a Python package:
- Linux: notify-send (libnotify)
- macOS: osascript's `display notification`
- Windows: a toast, through Windows PowerShell
- WSL: the Windows toast, through powershell.exe, as WSL has no desktop of
  its own

The text is never put into a command line where it could be read as code: it
is an argument of its own for notify-send and osascript, and goes into the
PowerShell script as base64.
"""

from __future__ import annotations

import base64
import platform
import re
import shutil
import subprocess
from collections.abc import Callable

from .config import encode_text, is_wsl

TITLE = "Hearth reminder"
SECONDS = 20

# The app a toast is shown as. A toast must name an app that Windows knows;
# this is Windows PowerShell's own, which is there on every Windows 10 and 11.
_APP_ID = (
    r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
)

_TOAST = r"""
$ErrorActionPreference = 'Stop'
function Text($b64) {
  [Security.SecurityElement]::Escape(
    [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b64)))
}
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null
$title = Text '{title}'
$body = Text '{body}'
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$xml.LoadXml("<toast><visual><binding template=`"ToastGeneric`"><text>$title</text><text>$body</text></binding></visual></toast>")
$toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{app}').Show($toast)
"""

# Control characters cannot go in an argument of notify-send or osascript:
# a NUL byte made subprocess.run raise ValueError and ended the watcher
# (#500).
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")

Run = Callable[[list[str]], subprocess.CompletedProcess[bytes]]


def _run(argv: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(argv, capture_output=True, timeout=SECONDS, check=False)


def system() -> str:
    """linux, wsl, macos, windows, or another system's own name."""
    if is_wsl():
        return "wsl"
    return {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}.get(
        platform.system(), platform.system().lower()
    )


def toast_script(title: str, body: str) -> str:
    def b64(text: str) -> str:
        return base64.b64encode(text.encode("utf-8")).decode("ascii")

    return (
        _TOAST.replace("{title}", b64(title))
        .replace("{body}", b64(body))
        .replace("{app}", _APP_ID)
    )


def command(
    body: str,
    title: str = TITLE,
    on: str | None = None,
    which: Callable[[str], str | None] | None = None,
) -> list[str] | None:
    """The command that shows a notification on this system; None when the
    system has no way that Hearth knows of, or the program is missing."""
    which = which or shutil.which
    on = on or system()
    if on == "linux":
        program = which("notify-send")
        # After --, a body such as "- buy milk" is not read as an option.
        return [program, "--app-name=Hearth", "--", title, body] if program else None
    if on == "macos":
        program = which("osascript")
        if not program:
            return None
        script = [
            "on run argv",
            "display notification (item 2 of argv) with title (item 1 of argv)",
            "end run",
        ]
        lines = [arg for line in script for arg in ("-e", line)]
        return [program, *lines, title, body]
    if on in ("windows", "wsl"):
        # Windows PowerShell, not pwsh: PowerShell 7 cannot load the toast API.
        program = which("powershell.exe") or (
            "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
            if on == "wsl"
            else None
        )
        if not program:
            return None
        encoded = base64.b64encode(toast_script(title, body).encode("utf-16-le"))
        return [program, "-NoProfile", "-NonInteractive", "-EncodedCommand",
                encoded.decode("ascii")]  # fmt: skip
    return None


def notify(body: str, title: str = TITLE, run: Run = _run) -> str | None:
    """Show a desktop notification. None when it was shown, or why not."""
    # Half an emoji fits in no command line or script, and would end the
    # watcher (#395). Nor can a control character be in one: a NUL byte made
    # subprocess.run raise ValueError, which also ended the watcher (#500).
    text = encode_text(body).decode()
    argv = command(" ".join(_CONTROL.sub(" ", text).split()), title)
    if argv is None:
        return f"Hearth has no way to show a notification on {system()}"
    try:
        done = run(argv)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return f"{argv[0]} failed: {exc}"
    if done.returncode != 0:
        error = (done.stderr or b"").decode("utf-8", "replace").strip()
        return f"{argv[0]} failed: {error or f'exit code {done.returncode}'}"
    return None
