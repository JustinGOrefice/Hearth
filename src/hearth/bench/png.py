"""A small PNG of a few lines of text, drawn by hand, for the benchmark and the tests.

Nothing here reads pictures: a model does that. The letters are a bitmap font
of 5 by 7 dots, each dot drawn as a square of SCALE pixels, black on white, so
they are large and plain enough for a small vision model. There is no Pillow
in Hearth, and a PNG needs only zlib.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Sequence

SCALE = 8  # pixels a dot: a letter is 40 by 56
_WIDE, _HIGH = 5, 7  # dots in a letter
_ACROSS, _DOWN = _WIDE + 1, _HIGH + 4  # dots from one letter, or line, to the next
_MARGIN = 5  # dots around the text

# Bands of letters side by side, each under its name.
_FONT = """\
A     B     C     D     E     F     G     H     I     J     K     L     M
.###. ####. .###. ####. ##### ##### .###. #...# .###. ..### #...# #.... #...#
#...# #...# #...# #...# #.... #.... #...# #...# ..#.. ...#. #..#. #.... ##.##
#...# #...# #.... #...# #.... #.... #.... #...# ..#.. ...#. #.#.. #.... #.#.#
##### ####. #.... #...# ####. ####. #.### ##### ..#.. ...#. ##... #.... #.#.#
#...# #...# #.... #...# #.... #.... #...# #...# ..#.. ...#. #.#.. #.... #...#
#...# #...# #...# #...# #.... #.... #...# #...# ..#.. #..#. #..#. #.... #...#
#...# ####. .###. ####. ##### #.... .###. #...# .###. .##.. #...# ##### #...#
N     O     P     Q     R     S     T     U     V     W     X     Y     Z
#...# .###. ####. .###. ####. .#### ##### #...# #...# #...# #...# #...# #####
##..# #...# #...# #...# #...# #.... ..#.. #...# #...# #...# #...# #...# ....#
##..# #...# #...# #...# #...# #.... ..#.. #...# #...# #...# .#.#. .#.#. ...#.
#.#.# #...# ####. #...# ####. .###. ..#.. #...# #...# #.#.# ..#.. ..#.. ..#..
#..## #...# #.... #.#.# #.#.. ....# ..#.. #...# #...# #.#.# .#.#. ..#.. .#...
#..## #...# #.... #..#. #..#. ....# ..#.. #...# .#.#. ##.## #...# ..#.. #....
#...# .###. #.... .##.# #...# ####. ..#.. .###. ..#.. #...# #...# ..#.. #####
0     1     2     3     4     5     6     7     8     9     .     :     -
.###. ..#.. .###. .###. ...#. ##### ..##. ##### .###. .###. ..... ..... .....
#...# .##.. #...# #...# ..##. #.... .#... ....# #...# #...# ..... .##.. .....
#..## ..#.. ....# ....# .#.#. ####. #.... ...#. #...# #...# ..... .##.. .....
#.#.# ..#.. ...#. ..##. #..#. ....# ####. ..#.. .###. .#### ..... ..... #####
##..# ..#.. ..#.. ....# ##### ....# #...# .#... #...# ....# ..... .##.. .....
#...# ..#.. .#... #...# ...#. #...# #...# .#... #...# ...#. .##.. .##.. .....
.###. .###. ##### .###. ...#. .###. .###. .#... .###. .##.. .##.. ..... .....
"""


def _glyphs() -> dict[str, list[str]]:
    lines = _FONT.splitlines()
    found = {" ": ["." * _WIDE] * _HIGH}
    for top in range(0, len(lines), _HIGH + 1):
        for at, name in enumerate(lines[top].split()):
            left = at * _ACROSS
            found[name] = [
                row[left : left + _WIDE] for row in lines[top + 1 : top + 1 + _HIGH]
            ]
    return found


_GLYPHS = _glyphs()


def _dots(lines: Sequence[str]) -> list[str]:
    """The picture's rows of dots, "#" where one is black."""
    across = max(len(line) for line in lines) * _ACROSS - 1
    gap = ["." * across] * (_DOWN - _HIGH)
    rows: list[str] = []
    for line in lines:
        rows += gap if rows else []
        rows += [
            ".".join(_GLYPHS[letter][row] for letter in line).ljust(across, ".")
            for row in range(_HIGH)
        ]
    side = "." * _MARGIN
    edge = ["." * (across + 2 * _MARGIN)] * _MARGIN
    return [*edge, *(side + row + side for row in rows), *edge]


def _chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


def make_png(lines: Sequence[str]) -> bytes:
    """A picture of the lines, in capital letters, digits, spaces and ".:-"."""
    dots = _dots(lines)
    # Eight bits of red, green and blue a pixel, the form every reader takes.
    header = struct.pack(
        ">IIBBBBB", len(dots[0]) * SCALE, len(dots) * SCALE, 8, 2, 0, 0, 0
    )
    pixels = {".": b"\xff\xff\xff" * SCALE, "#": b"\x00\x00\x00" * SCALE}
    # Each row of pixels starts with its filter, 0 for none.
    rows = [(b"\x00" + b"".join(pixels[dot] for dot in row)) * SCALE for row in dots]
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(b"".join(rows), 9))
        + _chunk(b"IEND", b"")
    )
