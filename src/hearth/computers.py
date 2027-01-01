"""Which paths are on another computer, by their text alone.

Nothing here opens a path, or asks whether it is there: on Windows that already
connects to the computer it names.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# Only Windows reads //HOST/share as a folder on another computer: elsewhere it is
# a folder of this one.
_WINDOWS = os.name == "nt"
# Windows' two names for the folders of the Linux systems on this computer.
_WSL_COMPUTERS = {"wsl.localhost", "wsl$"}
# A drive of this computer by its long name, as in \\?\C:\Users.
_LONG_DRIVE = re.compile(r"\\\\[?.]\\[A-Za-z]:(?:\\|\Z)")


def computer_named(path: str) -> str | None:
    r"""The other computer whose files a path names, or None if it names none.

    To open \\HOST\share\x, or only to ask whether it is there, Windows connects
    to HOST and may sign in there as the user. So the text alone has to tell.
    Windows has some twenty spellings of such a path, so one that begins like
    them counts as another computer's unless it is known to be here.

    Where the text does not say for sure which computer it is, the whole text
    stands for it, so that a yes to one path is no yes to another's: the longer
    spellings, as \\?\UNC\HOST, and any path with a `..`, as \\A\..\B\x
    is on B to Git Bash and \\.\C:\..\UNC\HOST leaves the drive it names.
    """
    if not _WINDOWS:
        return None
    text = path.strip().replace("/", "\\")
    if text.startswith("\\??\\"):
        text = f"\\\\?\\{text[4:]}"
    if not text.startswith("\\\\"):
        return None
    names = text.strip("\\").split("\\")
    if ".." in names:
        return text
    if names[0].lower() in _WSL_COMPUTERS or _LONG_DRIVE.match(text):
        return None
    # `;` begins the name of a part of Windows: \\;LanmanRedirector\HOST\x.
    return text if names[0][:1] in ("", "?", ".", ";") else names[0].lower()


def other_computer(path: str, cwd: Path | None = None) -> str | None:
    """As computer_named, but None also for the computer that the working or the
    home directory is on: Hearth reads there already. A relative path is on the
    computer of the folder it starts from."""
    path = os.path.expanduser(path)
    named = computer_named(path)
    if named is None:
        return out_of_share(path, str(cwd or ""))
    own = (str(cwd or ""), os.path.expanduser("~"))
    return None if named in map(computer_named, own) else named


def out_of_share(path: str, folder: str) -> str | None:
    r"""The whole path, for one whose `..` lead out of the share its folder is
    on, or None. From \\A\share\x, ..\..\..\B\y is on B to Git Bash."""
    # Also from \\wsl.localhost, which is this computer and a share all the same.
    text = folder.replace("/", "\\")
    if not _WINDOWS or ".." not in path or not text.startswith("\\\\"):
        return None
    if _LONG_DRIVE.match(text):
        return None
    if re.match(r"[A-Za-z]:", path):
        return None
    names = [name for name in re.split(r"[\\/]", folder) if name] or [""]
    # The folders inside the share: \\HOST\share\x has one, as has
    # \\?\UNC\HOST\share\x. One that begins with a slash is in none of them.
    inside = len(names) - (4 if names[0] in ("?", ".", "??") else 2)
    if path[:1] in ("/", "\\"):
        inside = 0
    for name in re.split(r"[\\/]+", path):
        if name.rstrip(" ") == "..":
            inside -= 1
            if inside < 0:
                return f"{folder}/{path}".replace("/", "\\")
        elif name not in ("", "."):
            inside += 1
    return None
