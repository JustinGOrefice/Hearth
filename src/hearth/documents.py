"""The text of PDF, Word, Excel and PowerPoint files, for read_file.

Word, Excel and PowerPoint files (.docx, .xlsx, .pptx) are zip files of XML,
read here with the standard library. A PDF needs pypdf (the `documents`
extra) or poppler's `pdftotext`, whichever is there, pypdf first.

Pages, sheets and slides are marked with a line such as `--- page 2 ---`, so
the model can say where something is and read a range of lines.
"""

from __future__ import annotations

import functools
import math
import operator
import re
import shutil
import subprocess
import time
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import NamedTuple
from xml.etree import ElementTree

# A document's text can be much smaller than the file: a PDF of scans or a
# deck of pictures. The text is cut to read_file's limits afterwards.
MAX_DOCUMENT_BYTES = 50 * 1024 * 1024
# Each XML part read from a zip, so a small zip that unpacks to gigabytes
# fails instead of filling memory.
_MAX_PART_BYTES = 64 * 1024 * 1024
# A workbook's text, which padding cells into their columns can make far
# larger than the XML it came from.
_MAX_TEXT_CHARS = 64 * 1024 * 1024
_PDF_SECONDS = 60

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"

PDF_INSTALL_HINT = (
    "reading a PDF needs pypdf or pdftotext. In Hearth's folder, run "
    "`uv sync --extra documents` to add pypdf, or install poppler "
    "(poppler-utils on Linux, `brew install poppler` on macOS), which has "
    "pdftotext"
)
CRYPTO_HINT = (
    "this PDF is encrypted, and pypdf needs the cryptography package to read "
    "it. In Hearth's folder, run `uv sync --extra documents` to add it, or "
    "install poppler, which has pdftotext"
)
NO_TEXT = "no text found: this PDF may be scanned images"
PDF_LOCKED = "it is a PDF locked with a password"


class DocumentError(Exception):
    """A document could not be read, with a reason the model can act on."""


def is_document(path: Path) -> bool:
    return path.suffix.lower() in _READERS


def document_text(path: Path) -> str:
    """The text of a .pdf, .docx, .xlsx or .pptx file, with its parts marked."""
    reader = _READERS[path.suffix.lower()]
    try:
        return reader(path)
    except (
        zipfile.BadZipFile,
        KeyError,
        ElementTree.ParseError,
        zlib.error,  # a damaged member
        EOFError,  # a file cut short
        RuntimeError,  # a member locked with a password
        NotImplementedError,  # a compression zipfile does not know
    ) as error:
        kind = path.suffix.lower()
        raise DocumentError(
            f"{path} could not be read as a {kind} file ({error})"
        ) from error


def _marked(kind: str, parts: Iterable[tuple[str, str]]) -> str:
    sections = []
    for name, text in parts:
        sections.append(f"--- {kind} {name} ---")
        if text.strip():
            sections.append(text.rstrip())
    return "\n".join(sections)


# -- PDF -----------------------------------------------------------------------


def _pdf_text(path: Path) -> str:
    try:
        pages = _pypdf_pages(path)
    except _NeedsCrypto as error:
        # An AES-encrypted PDF, often with an empty password that only sets
        # permissions: pypdf needs cryptography for it, pdftotext does not.
        pages = _pdftotext_pages(path)
        if pages is None:
            raise DocumentError(f"{path}: {CRYPTO_HINT} ({error})") from error
    else:
        if pages is None:
            pages = _pdftotext_pages(path)
    if pages is None:
        raise DocumentError(f"{path}: {PDF_INSTALL_HINT}")
    if not any(page.strip() for page in pages):
        raise DocumentError(f"{path}: {NO_TEXT}")
    return _marked("page", [(str(n), page) for n, page in enumerate(pages, 1)])


class _NeedsCrypto(Exception):
    """pypdf needs the cryptography package to decrypt this PDF."""


def _pypdf_pages(path: Path) -> list[str] | None:
    try:
        from pypdf import PdfReader
        from pypdf.errors import DependencyError, PyPdfError
    except ImportError:
        return None
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError(f"{path}: {PDF_LOCKED}")
        # Many pages can share one small, compressed stream of text, so a
        # small file can take hours and gigabytes: stop at a size or a time.
        pages = []
        left = _MAX_TEXT_CHARS
        deadline = time.monotonic() + _PDF_SECONDS
        for page in reader.pages:
            text = page.extract_text() or ""
            left -= len(text)
            if left < 0:
                raise DocumentError(f"{path}: the PDF's text is over 64 MB")
            if time.monotonic() > deadline:
                raise DocumentError(
                    f"{path}: reading the PDF's text took over {_PDF_SECONDS}s"
                )
            pages.append(text)
        return pages
    except DocumentError:
        raise
    except DependencyError as error:
        raise _NeedsCrypto(str(error)) from error
    except (PyPdfError, ValueError, KeyError, OSError) as error:
        raise DocumentError(f"{path} could not be read as a PDF ({error})") from error


def _pdftotext_pages(path: Path) -> list[str] | None:
    program = shutil.which("pdftotext")
    if program is None:
        return None
    try:
        done = subprocess.run(
            [program, "-enc", "UTF-8", "-layout", str(path), "-"],
            capture_output=True,
            timeout=_PDF_SECONDS,
        )
    except subprocess.TimeoutExpired as error:
        raise DocumentError(f"pdftotext took over {_PDF_SECONDS}s") from error
    if done.returncode != 0:
        message = done.stderr.decode("utf-8", errors="replace").strip()
        raise DocumentError(f"{path} could not be read as a PDF ({message})")
    if len(done.stdout) > _MAX_TEXT_CHARS:
        raise DocumentError(f"{path}: the PDF's text is over 64 MB")
    # pdftotext ends each page with a form feed.
    pages = done.stdout.decode("utf-8", errors="replace").split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    return pages


# -- zip files of XML ----------------------------------------------------------


def _xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    with archive.open(name) as part:
        data = part.read(_MAX_PART_BYTES + 1)
    if len(data) > _MAX_PART_BYTES:
        raise DocumentError(f"{name} in the file unpacks to over 64 MB")
    return ElementTree.fromstring(data)


def _targets(archive: zipfile.ZipFile, part: str) -> dict[str, str]:
    """A part's relationships: id to the path of the part it points to."""
    folder = PurePosixPath(part).parent
    rels = folder / "_rels" / f"{PurePosixPath(part).name}.rels"
    if str(rels) not in archive.namelist():
        return {}
    targets = {}
    for rel in _xml(archive, str(rels)).iter(f"{_REL}Relationship"):
        target = rel.get("Target", "")
        if target.startswith("/"):
            resolved = target.lstrip("/")
        else:
            resolved = _normalize(folder / target)
        targets[rel.get("Id", "")] = resolved
    return targets


def _normalize(path: PurePosixPath) -> str:
    parts: list[str] = []
    for piece in path.parts:
        if piece == "..":
            if parts:
                parts.pop()
        elif piece != ".":
            parts.append(piece)
    return "/".join(parts)


# -- Word ----------------------------------------------------------------------


def _docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        body = _xml(archive, "word/document.xml").find(f"{_W}body")
    if body is None:
        return ""
    return "\n".join(_word_blocks(body))


def _word_blocks(parent: ElementTree.Element) -> Iterator[str]:
    """Paragraphs as lines, and a table's rows as tab-separated cells."""
    for child in parent:
        if child.tag == f"{_W}p":
            yield _word_paragraph(child)
        elif child.tag == f"{_W}tbl":
            # Only the table's own rows: a table nested in a cell is read
            # with that cell, on one line, its tabs turned to spaces.
            for row in child.findall(f"{_W}tr"):
                cells = [
                    " ".join(_word_blocks(cell)).replace("\t", " ").strip()
                    for cell in row.findall(f"{_W}tc")
                ]
                yield "\t".join(cells)
        elif child.tag == f"{_W}sdt":
            content = child.find(f"{_W}sdtContent")
            if content is not None:
                yield from _word_blocks(content)


def _word_paragraph(paragraph: ElementTree.Element) -> str:
    pieces = []
    for node in paragraph.iter():
        if node.tag == f"{_W}t":
            pieces.append(node.text or "")
        elif node.tag == f"{_W}tab":
            pieces.append("\t")
        elif node.tag in (f"{_W}br", f"{_W}cr"):
            pieces.append("\n")
    return "".join(pieces)


# -- Excel ---------------------------------------------------------------------


_EXCEL_COLUMNS = 16384  # A to XFD
_CELL_REF = re.compile(r"([A-Z]+)(\d+)")


def _xlsx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        workbook = "xl/workbook.xml"
        targets = _targets(archive, workbook)
        shared = _shared_strings(archive)
        book = _xml(archive, workbook)
        styles = _number_styles(archive, book)
        sheets = []
        left = [_MAX_TEXT_CHARS]
        for sheet in book.iter(f"{_S}sheet"):
            target = targets.get(sheet.get(f"{_R}id", ""))
            if target is None or target not in archive.namelist():
                continue
            rows = _sheet_rows(_xml(archive, target), shared, styles, left)
            sheets.append((sheet.get("name", ""), "\n".join(rows)))
    return _marked("sheet", sheets)


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    name = "xl/sharedStrings.xml"
    if name not in archive.namelist():
        return []
    return [
        "".join(t.text or "" for t in item.iter(f"{_S}t"))
        for item in _xml(archive, name).iter(f"{_S}si")
    ]


def _column(letters: str) -> int:
    number = 0
    for letter in letters:
        number = number * 26 + ord(letter) - ord("A") + 1
    return number - 1


def _sheet_rows(
    sheet: ElementTree.Element,
    shared: list[str],
    styles: dict[str, Callable[[str], str]],
    left: list[int],
) -> list[str]:
    """Each row's cells, tab-separated, with a cell's place kept across gaps.

    left holds the characters the workbook's text may still take.
    """
    rows = []
    for row in sheet.iter(f"{_S}row"):
        cells: dict[int, str] = {}
        at = -1
        for cell in row.findall(f"{_S}c"):
            # A cell without a reference is the one after the last, empty or not.
            match = _CELL_REF.match(cell.get("r", ""))
            at = _column(match.group(1)) if match else at + 1
            if at >= _EXCEL_COLUMNS:
                continue  # not a real cell, and would be billions of tabs
            if value := _cell_value(cell, shared, styles):
                cells[at] = value
        if cells:
            left[0] -= sum(map(len, cells.values())) + max(cells) + 1
            if left[0] < 0:
                raise DocumentError("the workbook's text is over 64 MB")
            rows.append("\t".join(cells.get(i, "") for i in range(max(cells) + 1)))
    return rows


def _cell_value(
    cell: ElementTree.Element,
    shared: list[str],
    styles: dict[str, Callable[[str], str]],
) -> str:
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        return "".join(t.text or "" for t in cell.iter(f"{_S}t"))
    value = cell.findtext(f"{_S}v") or ""
    if kind == "s":
        try:
            return shared[int(value)]
        except (ValueError, IndexError):
            return ""
    if kind == "b":
        return "TRUE" if value == "1" else "FALSE"
    # Only a number: a formula's text and an ISO date (type d) read as they are.
    if kind == "n" and (show := styles.get(cell.get("s", "0"))):
        return show(value)
    return value


# Excel stores a date as a count of days, a time as a part of a day and 19% as
# 0.19. Only the cell's number format tells them from other numbers (#386).

_DAY_SECONDS = 24 * 60 * 60
_LAST_DAY = 2958465  # 31 December 9999, the last date Excel has
_DAYS_TO_1904 = 1462  # how far the 1904 setting's day 0 is from the usual one
_NUMBER = r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:E[-+]?[0-9]+)?"
_IS_NUMBER = re.compile(_NUMBER, re.IGNORECASE)

# Excel's own formats, which a file names by number alone, each as a code of
# its kind. 27 to 36 and 50 to 58 are East Asian, and some of those are a date
# in one language and a time in another. A date's code does for both: it shows
# a value below 1 as a time.
_BUILT_IN_FORMATS = {
    str(number): code
    for code, numbers in {
        "0%": (9, 10),
        "yyyy-mm-dd": (
            *range(14, 18),
            22,
            *range(27, 32),
            *range(34, 37),
            *range(50, 59),
        ),
        "h:mm": (*range(18, 22), 32, 33),
        "mm:ss": (45, 47),
        "[h]:mm": (46,),
    }.items()
    for number in numbers
}

_FORMAT_TOKEN = re.compile(
    rf"""
      "[^"]*"? | \\. | _. | \*.  # quoted, escaped, a gap, a filler: no codes
    | (?P<hours> \[H+\] | H+ )
    | (?P<minutes> \[M+\] )
    | (?P<seconds> (?: \[S+\] | S+ ) (?: \.0+ )? )
    | \[ (?P<test> <= | >= | <> | < | > | = ) (?P<limit> {_NUMBER} ) \]
    | \[ [^\]]* \]?  # a colour, a currency or a language
    | AM/PM | A/P
    | (?P<day> D+ )  # of the month, or with 3 and more of the week
    | (?P<date> Y+ | M{{3,}} )
    | (?P<m> M{{1,2}} )  # a month, or minutes
    | (?P<percent> % )
    | (?P<text> @ )
    | (?P<end> ; )
    # A digit's place, or a letter that no date has. A, B, E and G are in East
    # Asian dates, and T is in 2027-01-01T14:30.
    | (?P<other> [0\#?] | (?! [ABEGT] ) [A-Z] )
    | .
    """,
    re.IGNORECASE | re.DOTALL | re.VERBOSE,
)
_CLOCK = ("hours", "minutes", "seconds")

_TESTS: dict[str, Callable[[float, float], bool]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "=": operator.eq,
    "<>": operator.ne,
}
# The values each section of a format is for when it doesn't say, in a format
# of one section, two and three.
_ANY = (">=", -math.inf)
_SECTION_TESTS = (
    (_ANY,),
    ((">=", 0.0), _ANY),
    ((">", 0.0), ("<", 0.0), _ANY),
)


class _Section(NamedTuple):
    """One section of a number format: `0%;[Red]-0%` has two."""

    test: str
    limit: float
    # date, day (no month or year), day and time, time, duration, percent, or
    # empty for any other number.
    kind: str
    seconds: bool  # shown even when they are 0


def _number_styles(
    archive: zipfile.ZipFile, book: ElementTree.Element
) -> dict[str, Callable[[str], str]]:
    """What shows a stored number as it is meant, by the style its cell names.

    A style that leaves numbers as they are stored is not in it.
    """
    try:
        root = _xml(archive, "xl/styles.xml")
    except Exception:  # noqa: BLE001 - the numbers can be read without the styles
        return {}
    settings = book.find(f"{_S}workbookPr")
    from_1904 = settings is not None and settings.get("date1904") in ("1", "true")
    codes = dict(_BUILT_IN_FORMATS)
    for custom in root.iterfind(f"{_S}numFmts/{_S}numFmt"):
        codes[custom.get("numFmtId", "")] = custom.get("formatCode", "")
    styles: dict[str, Callable[[str], str]] = {}
    for index, style in enumerate(root.iterfind(f"{_S}cellXfs/{_S}xf")):
        sections = _format_sections(codes.get(style.get("numFmtId", "0"), ""))
        if any(section.kind for section in sections):
            styles[str(index)] = functools.partial(
                _shown_number, sections, _DAYS_TO_1904 if from_1904 else 0
            )
    return styles


@functools.lru_cache
def _format_sections(code: str) -> tuple[_Section, ...]:
    if len(code) > 255:  # more than Excel allows
        return ()
    parts: list[list[re.Match[str]]] = [[]]
    for token in _FORMAT_TOKEN.finditer(code):
        if token.lastgroup == "end":
            parts.append([])
        else:
            parts[-1].append(token)
    # A last section with an @ is for text, as in yyyy-mm-dd;@, and so is a
    # fourth one.
    if len(parts) > 1 and any(token.lastgroup == "text" for token in parts[-1]):
        parts.pop()
    parts = parts[:3]
    sections = []
    for part, (test, limit) in zip(parts, _SECTION_TESTS[len(parts) - 1], strict=True):
        for token in part:
            if token.lastgroup == "limit":  # it does say, as in [<1]h:mm
                test, limit = token["test"], float(token["limit"])
        sections.append(_Section(test, limit, *_section_kind(part)))
    return tuple(sections)


def _section_kind(tokens: list[re.Match[str]]) -> tuple[str, bool]:
    names = [token.lastgroup for token in tokens if token.lastgroup]
    if "percent" in names:
        return "percent", False
    if "other" in names:
        return "", False
    for at, name in enumerate(names):
        if name == "m":
            after_hours = names[max(at - 1, 0)] == "hours"
            before_seconds = names[at + 1 : at + 2] == ["seconds"]
            names[at] = "minutes" if after_hours or before_seconds else "date"
    if "date" in names:
        return "date", False
    clock = any(name in _CLOCK for name in names)
    if "day" in names:
        return "day and time" if clock else "day", False
    if not clock:
        return "", False
    # Five minutes in mm:ss are given as 00:05:00: 00:05 would look like 5
    # seconds beside 00:04:50.
    seconds = "seconds" in names and "hours" not in names
    # [h] counts on past 24, where h starts again.
    total = any(token.lastgroup in _CLOCK and token[0][0] == "[" for token in tokens)
    return "duration" if total else "time", seconds


def _shown_number(sections: tuple[_Section, ...], first_day: int, value: str) -> str:
    """A stored number as its format means it, or as it is stored."""
    if not _IS_NUMBER.fullmatch(value):
        return value
    number = float(value)
    for section in sections:
        if _TESTS[section.test](number, section.limit):
            break
    else:
        return value
    if section.kind == "percent" and math.isfinite(number):
        # The 15 digits Excel itself goes by, as 29% can be stored as
        # 0.28999999999999998. Not cut to the format's: 19.5% in 0% isn't 20%.
        percent = Decimal(f"{number:.15g}").scaleb(2)
        return f"{percent:f}%"
    if section.kind and 0 <= number < _LAST_DAY + 1:
        return _shown_time(section, first_day, number) or value
    return value


def _shown_time(section: _Section, first_day: int, number: float) -> str:
    """A count of days as a date, a time or both; empty if it is better as stored."""
    day, rest = divmod(round(number * _DAY_SECONDS), _DAY_SECONDS)
    hours, seconds = divmod(rest, 60 * 60)
    minutes, seconds = divmod(seconds, 60)
    after = f":{minutes:02}"
    if seconds or section.seconds:
        after += f":{seconds:02}"
    kind = section.kind
    amount = number < 366  # less than a year of days
    # A day without a month or year mostly counts days, as in d" days "h:mm, or
    # names what WEEKDAY() gives, as in dddd. So less than a year of them is no
    # date in 1900: 12 stays 12, and with a time they are given in hours, as
    # below.
    if amount and kind == "day":
        return ""
    if amount and kind == "day and time":
        kind = "time"
    clock = f"{hours:02}{after}"
    if kind == "time" and number < 1:
        return clock
    # A time of day (h:mm) leaves out whole days without a sign of it, and a
    # reader should know of them. Less than a year of them is taken for hours
    # added up, and all are given: 37:30, where the cell shows 13:30. More is a
    # moment, given with the date the cell leaves out.
    if kind == "duration" or (amount and kind == "time"):
        return f"{day * 24 + hours}{after}"
    day += first_day
    if day > _LAST_DAY:
        return ""
    if day == 0:  # the day before 1 January 1900: a time with no date
        return clock if rest else ""
    if day == 60:
        shown = "1900-02-29"  # Excel has this day, though 1900 was no leap year
    else:
        # So its days before that one are counted from a day later.
        start = date(1899, 12, 31 if day < 60 else 30)
        shown = (start + timedelta(day)).isoformat()
    return f"{shown} {clock}" if rest or kind == "time" else shown


# -- PowerPoint ----------------------------------------------------------------


def _pptx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        presentation = "ppt/presentation.xml"
        targets = _targets(archive, presentation)
        slides = []
        left = _MAX_TEXT_CHARS  # a deck can list one large slide many times
        ids = _xml(archive, presentation).iter(f"{_P}sldId")
        for number, slide in enumerate(ids, 1):
            target = targets.get(slide.get(f"{_R}id", ""))
            if target is None or target not in archive.namelist():
                continue
            paragraphs = [
                _slide_paragraph(p) for p in _xml(archive, target).iter(f"{_A}p")
            ]
            text = "\n".join(p for p in paragraphs if p.strip())
            left -= len(text)
            if left < 0:
                raise DocumentError("the presentation's text is over 64 MB")
            slides.append((str(number), text))
    return _marked("slide", slides)


def _slide_paragraph(paragraph: ElementTree.Element) -> str:
    pieces = []
    for node in paragraph.iter():
        if node.tag == f"{_A}t":
            pieces.append(node.text or "")
        elif node.tag == f"{_A}br":
            pieces.append("\n")
    return "".join(pieces)


_READERS: dict[str, Callable[[Path], str]] = {
    ".pdf": _pdf_text,
    ".docx": _docx_text,
    ".xlsx": _xlsx_text,
    ".pptx": _pptx_text,
}

FORMATS = ", ".join(_READERS)
