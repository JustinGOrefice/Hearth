"""The text of PDF, Word, Excel and PowerPoint files, for read_file.

Word, Excel and PowerPoint files (.docx, .xlsx, .pptx) are zip files of XML,
read here with the standard library. A PDF needs pypdf (the `documents`
extra) or poppler's `pdftotext`, whichever is there, pypdf first.

Pages, sheets and slides are marked with a line such as `--- page 2 ---`, so
the model can say where something is and read a range of lines.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path, PurePosixPath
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
            raise DocumentError(f"{path} is a PDF locked with a password")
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
        sheets = []
        left = [_MAX_TEXT_CHARS]
        for sheet in _xml(archive, workbook).iter(f"{_S}sheet"):
            target = targets.get(sheet.get(f"{_R}id", ""))
            if target is None or target not in archive.namelist():
                continue
            rows = _sheet_rows(_xml(archive, target), shared, left)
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
    sheet: ElementTree.Element, shared: list[str], left: list[int]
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
            if value := _cell_value(cell, shared):
                cells[at] = value
        if cells:
            left[0] -= sum(map(len, cells.values())) + max(cells) + 1
            if left[0] < 0:
                raise DocumentError("the workbook's text is over 64 MB")
            rows.append("\t".join(cells.get(i, "") for i in range(max(cells) + 1)))
    return rows


def _cell_value(cell: ElementTree.Element, shared: list[str]) -> str:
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
    return value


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
