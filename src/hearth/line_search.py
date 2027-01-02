"""The lines of a text that match a regular expression, for grep.

A pattern that can be slow is matched in a process of its own, which is this file
run as a script (see _LineSearch in tools.py). So it imports nothing of Hearth's.
"""

from __future__ import annotations

import faulthandler
import io
import marshal
import re
import sys
from collections.abc import Iterator


def matching_lines(
    regex: re.Pattern[str], text: str, preview: int
) -> Iterator[tuple[int, str]]:
    """The number of each line that matches, and its first characters."""
    # As in a file opened as text, a line ends at \n, \r\n or \r.
    for number, line in enumerate(io.StringIO(text, newline=None), start=1):
        if regex.search(line):
            yield number, line.strip()[:preview]


def _main() -> None:
    """Answer each text with its lines that match and a None after the last.

    By marshal, which keeps every character, half an emoji too.
    """
    texts, answers = sys.stdin.buffer, sys.stdout.buffer
    pattern, flags, preview, seconds = marshal.load(texts)
    # No thread of Python's gets a turn while re is in a line. This one is in C,
    # and ends the process even if Hearth is gone.
    faulthandler.dump_traceback_later(seconds, exit=True)
    try:
        regex = re.compile(pattern, flags)
        while True:
            for found in matching_lines(regex, marshal.load(texts), preview):
                marshal.dump(found, answers)
                answers.flush()  # or it is lost if the next line is a slow one
            marshal.dump(None, answers)
            answers.flush()
    except Exception as error:  # noqa: BLE001 - told as if Hearth had run into it
        marshal.dump(f"{type(error).__name__}: {error}", answers)


if __name__ == "__main__":
    _main()
