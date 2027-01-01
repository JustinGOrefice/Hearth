"""PDF, Word, Excel and PowerPoint files: read by read_file (#165), and
written by no tool (#385).

The fixtures are built here: the Office files with zipfile, the PDF with the
benchmark's hand-written make_pdf.
"""

import errno
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from xml.sax.saxutils import quoteattr

import httpx
import pytest

from hearth import documents, tools
from hearth.bench.pdf import make_pdf
from hearth.tools import (
    EditFileTool,
    ReadFileTool,
    ReplaceInFilesTool,
    ToolContext,
    ToolError,
    WebFetchTool,
    WriteFileTool,
)

from .symlinks import make_symlink

HAS_PYPDF = importlib.util.find_spec("pypdf") is not None
HAS_PDFTOTEXT = shutil.which("pdftotext") is not None

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    work = tmp_path / "work"
    work.mkdir()
    return ToolContext(cwd=work, memory_path=tmp_path / "home" / "memory.md")


def read(ctx: ToolContext, path: str, **args: int) -> str:
    return ReadFileTool().run({"path": path, **args}, ctx)


def read_here(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read documents in this process, where a test can change the reader."""
    monkeypatch.setattr(tools, "document_text", documents._read)


def write_zip(path: Path, parts: dict[str, str]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in parts.items():
            archive.writestr(name, text)


def rels(targets: dict[str, str]) -> str:
    items = "".join(
        f'<Relationship Id="{rid}" Type="x" Target="{target}"/>'
        for rid, target in targets.items()
    )
    return f'<Relationships xmlns="{REL}">{items}</Relationships>'


def run(text: str) -> str:
    return f"<w:r><w:t>{text}</w:t></w:r>"


def make_docx(path: Path) -> None:
    cell = "<w:tc><w:p>{}</w:p></w:tc>"
    table = "<w:tbl>{}</w:tbl>".format(
        "".join(
            "<w:tr>" + "".join(cell.format(run(c)) for c in row) + "</w:tr>"
            for row in (["Item", "Cost"], ["Paint", "$40"])
        )
    )
    body = (
        f"<w:p>{run('Kitchen plan')}</w:p>"
        f"<w:p>{run('Budget:')}<w:r><w:tab/></w:r>{run('$900')}</w:p>"
        f"{table}"
        f"<w:sdt><w:sdtContent><w:p>{run('Signed, Ana')}</w:p></w:sdtContent></w:sdt>"
    )
    write_zip(
        path,
        {
            "word/document.xml": (
                f'<w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>'
            )
        },
    )


def make_xlsx(path: Path) -> None:
    def sheet(rows: str) -> str:
        return f'<worksheet xmlns="{S}"><sheetData>{rows}</sheetData></worksheet>'

    write_zip(
        path,
        {
            "xl/workbook.xml": (
                f'<workbook xmlns="{S}" xmlns:r="{R}"><sheets>'
                '<sheet name="Budget" sheetId="1" r:id="rId1"/>'
                '<sheet name="Notes" sheetId="2" r:id="rId2"/>'
                "</sheets></workbook>"
            ),
            "xl/_rels/workbook.xml.rels": rels(
                {"rId1": "worksheets/sheet1.xml", "rId2": "/xl/worksheets/sheet2.xml"}
            ),
            "xl/sharedStrings.xml": (
                f'<sst xmlns="{S}"><si><t>Item</t></si><si><t>Cost</t></si>'
                "<si><r><t>Pa</t></r><r><t>int</t></r></si></sst>"
            ),
            "xl/worksheets/sheet1.xml": sheet(
                '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c>'
                "</row>"
                '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="C2"><v>40.5</v></c>'
                '<c r="D2" t="b"><v>1</v></c></row>'
            ),
            "xl/worksheets/sheet2.xml": sheet(
                '<row r="1"><c r="A1" t="inlineStr"><is><t>Call Sam</t></is></c></row>'
            ),
        },
    )


def make_pptx(path: Path) -> None:
    def slide(*paragraphs: str) -> str:
        body = "".join(f"<a:p><a:r><a:t>{p}</a:t></a:r></a:p>" for p in paragraphs)
        return (
            f'<p:sld xmlns:p="{P}" xmlns:a="{A}"><p:cSld><p:spTree><p:sp>'
            f"<p:txBody>{body}</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
        )

    write_zip(
        path,
        {
            # Shown in the order of sldIdLst, not of the file names.
            "ppt/presentation.xml": (
                f'<p:presentation xmlns:p="{P}" xmlns:r="{R}"><p:sldIdLst>'
                '<p:sldId id="256" r:id="rId7"/><p:sldId id="257" r:id="rId3"/>'
                "</p:sldIdLst></p:presentation>"
            ),
            "ppt/_rels/presentation.xml.rels": rels(
                {"rId3": "slides/slide1.xml", "rId7": "slides/slide2.xml"}
            ),
            "ppt/slides/slide1.xml": slide("Next steps", "Hire a plumber"),
            "ppt/slides/slide2.xml": slide("Kitchen remodel"),
        },
    )


def test_read_file_reads_a_word_file(ctx: ToolContext) -> None:
    make_docx(ctx.cwd / "PLAN.DOCX")
    out = read(ctx, "PLAN.DOCX")
    assert out.splitlines() == [
        "1  Kitchen plan",
        "2  Budget:\t$900",
        "3  Item\tCost",
        "4  Paint\t$40",
        "5  Signed, Ana",
    ]


def test_read_file_reads_excel_sheet_by_sheet(ctx: ToolContext) -> None:
    make_xlsx(ctx.cwd / "budget.xlsx")
    out = read(ctx, "budget.xlsx")
    assert out.splitlines() == [
        "1  --- sheet Budget ---",
        "2  Item\tCost",
        "3  Paint\t\t40.5\tTRUE",
        "4  --- sheet Notes ---",
        "5  Call Sam",
    ]


def test_read_file_reads_slides_in_order(ctx: ToolContext) -> None:
    make_pptx(ctx.cwd / "deck.pptx")
    out = read(ctx, "deck.pptx")
    assert out.splitlines() == [
        "1  --- slide 1 ---",
        "2  Kitchen remodel",
        "3  --- slide 2 ---",
        "4  Next steps",
        "5  Hire a plumber",
    ]


def test_read_file_takes_offset_and_limit_in_a_document(ctx: ToolContext) -> None:
    make_pptx(ctx.cwd / "deck.pptx")
    out = read(ctx, "deck.pptx", offset=3, limit=2)
    assert out.splitlines() == [
        "3  --- slide 2 ---",
        "4  Next steps",
        "... (1 more lines; read again with offset 5)",
    ]


def test_a_broken_office_file_says_so(ctx: ToolContext) -> None:
    (ctx.cwd / "fake.docx").write_text("not a zip")
    with pytest.raises(ToolError, match=r"could not be read as a \.docx file"):
        read(ctx, "fake.docx")
    write_zip(ctx.cwd / "empty.xlsx", {"other.xml": "<x/>"})
    with pytest.raises(ToolError, match=r"could not be read as a \.xlsx file"):
        read(ctx, "empty.xlsx")


def test_a_part_that_unpacks_too_large_is_refused(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_here(monkeypatch)
    monkeypatch.setattr(documents, "_MAX_PART_BYTES", 100)
    make_docx(ctx.cwd / "plan.docx")
    with pytest.raises(ToolError, match="unpacks to over"):
        read(ctx, "plan.docx")


def test_the_binary_error_names_the_formats_read(ctx: ToolContext) -> None:
    (ctx.cwd / "old.doc").write_bytes(b"\xd0\xcf\x11\xe0\x00\x00")
    with pytest.raises(ToolError, match=r"binary.*\.pdf, \.docx, \.xlsx, \.pptx"):
        read(ctx, "old.doc")


# -- not written ---------------------------------------------------------------


@pytest.mark.parametrize("name", ["a.pdf", "b.docx", "sub/C.XLSX", "d.pptx"])
def test_a_document_is_not_one_to_write(ctx: ToolContext, name: str) -> None:
    # There or not: write_file put bare text in place of a Word file, and made
    # new ones that Word can't open (#385).
    path = ctx.cwd / name
    says = re.escape(
        f"can read {path.suffix.lower()} files but not write them, so nothing "
        f"was written to {path.name}. Tell the user so"
    )
    calls = [
        (WriteFileTool(), {"content": "Dear Sam"}),
        (EditFileTool(), {"old_text": "a", "new_text": "b"}),
        (ReplaceInFilesTool(), {"old": "a", "new": "b"}),
    ]
    for there in (False, True):
        if there:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"PK")
        for tool, args in calls:
            with pytest.raises(ToolError, match=says):
                tool.check_args({"path": name, **args}, ctx)


@pytest.mark.skipif(os.name != "nt", reason="a name like any other elsewhere")
@pytest.mark.parametrize("name", ["new.docx.", "new.docx ", "new.docx. ."])
def test_a_document_named_with_a_dot_or_space_after_is_not_one_to_write(
    ctx: ToolContext, name: str
) -> None:
    # Windows leaves them out of the name, so write_file made new.docx (#385).
    args = {"path": name, "content": "Dear Sam"}
    with pytest.raises(ToolError, match=r"nothing was written to new\.docx\. Tell"):
        WriteFileTool().check_args(args, ctx)


def test_a_link_to_a_document_is_not_one_to_write(ctx: ToolContext) -> None:
    make_docx(ctx.cwd / "plan.docx")
    make_symlink(ctx.cwd / "plan.txt", ctx.cwd / "plan.docx")
    with pytest.raises(ToolError, match=r"nothing was written to plan\.docx"):
        WriteFileTool().check_args({"path": "plan.txt", "content": "x"}, ctx)


def test_a_folder_named_like_a_document_is_only_a_folder(ctx: ToolContext) -> None:
    (ctx.cwd / "scans.pdf").mkdir()
    (ctx.cwd / "scans.pdf" / "notes.md").write_text("tenant\n")
    args = {"old": "tenant", "new": "lodger", "path": "scans.pdf"}
    ReplaceInFilesTool().check_args(args, ctx)
    assert ReplaceInFilesTool().run(args, ctx).endswith("notes.md: 1")


def test_replace_in_files_passes_over_a_pdf_of_plain_text(ctx: ToolContext) -> None:
    # All ASCII, so it passed for a text file, and the longer name moved the
    # parts that its table of offsets points to (#385).
    pdf = make_pdf([["The tenant pays."]])
    assert pdf.isascii()
    (ctx.cwd / "lease.pdf").write_bytes(pdf)
    (ctx.cwd / "notes.md").write_text("Ask the tenant.\n")

    out = ReplaceInFilesTool().run({"old": "tenant", "new": "leaseholder"}, ctx)

    assert out.splitlines() == [
        "Replaced tenant with leaseholder in 1 place in 1 file:",
        "notes.md: 1",
    ]
    assert (ctx.cwd / "lease.pdf").read_bytes() == pdf


# -- the process that reads a document -----------------------------------------


def test_a_document_that_takes_too_long_is_stopped(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Too little text on each slide for the limit on the text to stop it.
    ids = '<p:sldId r:id="rId1"/>' * 1000
    write_zip(
        ctx.cwd / "long.pptx",
        {
            "ppt/presentation.xml": (
                f'<p:presentation xmlns:p="{P}" xmlns:r="{R}">{ids}</p:presentation>'
            ),
            "ppt/_rels/presentation.xml.rels": rels({"rId1": "slides/slide1.xml"}),
            "ppt/slides/slide1.xml": "<s>" + "<x/>" * 500_000 + "</s>",
        },
    )
    monkeypatch.setattr(documents, "_SECONDS", 1)
    with pytest.raises(ToolError, match=r"long\.pptx: reading it took over 1 sec"):
        read(ctx, "long.pptx")


@pytest.mark.parametrize(
    ("limit", "text", "why"),
    [
        pytest.param(
            "_MEMORY_GB = 1",
            "str(len(bytes(2 * 1024**3)))",
            "reading it takes over 1 GB",
            marks=pytest.mark.skipif(
                sys.platform == "darwin", reason="has no limit that Python runs into"
            ),
        ),
        # Few bytes in a file can name the same text many times.
        ("_MAX_TEXT_CHARS = 10", "'x' * 11", "its text is over 64 MB"),
        # Hearth's own process splits it at more than new lines.
        ("_MAX_LINES = 2", "'1\\x85\\u2028\\n'", "its text has over 2 lines"),
    ],
)
def test_a_document_that_would_fill_the_memory_is_refused(
    limit: str, text: str, why: str
) -> None:
    script = (
        "from pathlib import Path\n"
        "from hearth import documents\n"
        f"documents.{limit}\n"
        f"documents._read = lambda path: {text}\n"
        "documents._main(Path('a.docx'))\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True)
    assert done.stdout.decode().startswith(f"a.docx: {why}")
    assert done.returncode == documents._REFUSED


def test_pdftotext_is_stopped_before_the_process_that_started_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Stopped with it running, that process left it behind on Linux.
    given = []

    def run(command: list[str], timeout: float, **_: object) -> None:
        given.append(timeout)
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(documents.shutil, "which", lambda name: "pdftotext")
    monkeypatch.setattr(documents.subprocess, "run", run)
    monkeypatch.setattr(documents.time, "monotonic", lambda: 100.0)
    for ends in (160, 140, 101):
        monkeypatch.setattr(documents, "_ends", ends)
        with pytest.raises(documents.DocumentError, match="took over"):
            documents._pdftotext_pages(Path(__file__))
    assert given == [55, 35, -4]


def test_a_program_that_has_no_time_left_is_stopped_at_once() -> None:
    command = [sys.executable, "-c", "import time; time.sleep(30)"]
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run(command, capture_output=True, timeout=-4)


def test_the_process_that_reads_finds_no_modules_beside_it_or_in_the_project(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = tmp_path / "reader.py"
    script.write_text(
        "import os, sys, zipfile\n"
        "text = os.getcwd() + chr(0xD800)\n"  # pypdf can give half a pair
        "sys.stdout.buffer.write(text.encode('utf-8', 'surrogatepass'))\n"
    )
    (tmp_path / "zipfile.py").write_text("raise SystemExit('not this one')")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(documents, "__file__", str(script))
    folder = Path(sys.executable).parent
    assert documents.document_text(Path("a.docx")) == f"{folder}\ud800"


def test_a_pdf_that_pdftotext_cannot_open_is_not_called_damaged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(documents, "_pypdf_pages", lambda path: None)
    monkeypatch.setattr(documents.shutil, "which", lambda name: "pdftotext")
    with pytest.raises(documents.DocumentError, match="read: No such file"):
        documents._read(tmp_path / "gone.pdf")


def test_macos_has_no_limit_on_memory_so_it_is_looked_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Ended(Exception):
        pass

    def end(code: int) -> None:
        raise Ended(code)

    used = iter([1024**3, 4 * 1024**3])
    resource = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda who: SimpleNamespace(ru_maxrss=next(used)),
    )
    monkeypatch.setitem(sys.modules, "resource", resource)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(documents.os, "_exit", end)
    with pytest.raises(Ended):
        documents._watch()
    assert next(used, None) is None


def test_a_reader_that_breaks_says_the_document_could_not_be_read(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = tmp_path / "reader.py"
    script.write_text("print('half of it', flush=True)\nraise TypeError")
    monkeypatch.setattr(documents, "__file__", str(script))
    make_docx(ctx.cwd / "plan.docx")
    with pytest.raises(ToolError, match=r"plan\.docx could not be read: it may be"):
        read(ctx, "plan.docx")


def test_a_document_is_read_without_a_home_folder(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "gone"))
    make_docx(ctx.cwd / "plan.docx")
    assert documents.document_text(ctx.cwd / "plan.docx")


def test_the_reason_an_office_file_cannot_be_read_does_not_quote_it(
    ctx: ToolContext,
) -> None:
    path = ctx.cwd / "plan.docx"
    write_zip(path, {"word/document.xml": "<a/>"})
    path.write_bytes(path.read_bytes().replace(b"word/", b"Paid/", 1))
    with pytest.raises(ToolError) as caught:
        read(ctx, "plan.docx")
    assert str(caught.value) == (
        f"{path} could not be read as a .docx file: it may be damaged, or locked "
        "with a password"
    )


def test_a_document_that_cannot_be_opened_says_why(ctx: ToolContext) -> None:
    with pytest.raises(documents.DocumentError, match="read: No such file"):
        documents.document_text(ctx.cwd / "gone.docx")


# -- PDF -----------------------------------------------------------------------

PAGES = [["Lease", "Rent is $1,450."], ["Notice: 60 days."], ["Deposit back in 30"]]


def no_pypdf(monkeypatch: pytest.MonkeyPatch) -> None:
    read_here(monkeypatch)
    monkeypatch.setattr(documents, "_pypdf_pages", lambda path: None)


@pytest.mark.skipif(not HAS_PYPDF, reason="pypdf is not installed")
def test_read_file_reads_a_pdf_with_pypdf(ctx: ToolContext) -> None:
    (ctx.cwd / "lease.pdf").write_bytes(make_pdf(PAGES))
    assert read(ctx, "lease.pdf").splitlines() == [
        "1  --- page 1 ---",
        "2  Lease",
        "3  Rent is $1,450.",
        "4  --- page 2 ---",
        "5  Notice: 60 days.",
        "6  --- page 3 ---",
        "7  Deposit back in 30",
    ]
    assert read(ctx, "lease.pdf", offset=4, limit=2).splitlines()[:2] == [
        "4  --- page 2 ---",
        "5  Notice: 60 days.",
    ]


@pytest.mark.skipif(not HAS_PDFTOTEXT, reason="pdftotext is not on the PATH")
def test_read_file_reads_a_pdf_with_pdftotext(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_pypdf(monkeypatch)
    (ctx.cwd / "lease.pdf").write_bytes(make_pdf(PAGES))
    out = read(ctx, "lease.pdf")
    assert "4  --- page 2 ---\n5  Notice: 60 days." in out
    assert "6  --- page 3 ---" in out


def test_a_pdf_without_a_reader_says_what_to_install(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_pypdf(monkeypatch)
    monkeypatch.setattr(documents.shutil, "which", lambda name: None)
    (ctx.cwd / "lease.pdf").write_bytes(make_pdf(PAGES))
    with pytest.raises(ToolError, match=r"uv sync --extra documents.*pdftotext"):
        read(ctx, "lease.pdf")


@pytest.mark.skipif(
    not (HAS_PYPDF or HAS_PDFTOTEXT), reason="no PDF reader is installed"
)
def test_a_pdf_with_no_text_may_be_scanned(ctx: ToolContext) -> None:
    (ctx.cwd / "scan.pdf").write_bytes(make_pdf([[], []]))
    with pytest.raises(ToolError, match="no text found: this PDF may be scanned"):
        read(ctx, "scan.pdf")


@pytest.mark.skipif(not HAS_PYPDF, reason="pypdf is not installed")
def test_a_broken_pdf_says_so(ctx: ToolContext) -> None:
    (ctx.cwd / "bad.pdf").write_bytes(b"%PDF-1.4\nnothing here")
    with pytest.raises(ToolError, match="could not be read as a PDF: it may be dam"):
        read(ctx, "bad.pdf")


@pytest.mark.skipif(not HAS_PYPDF, reason="pypdf is not installed")
def test_the_reason_a_pdf_cannot_be_read_does_not_quote_it(ctx: ToolContext) -> None:
    pdf = make_pdf([["Rent"]]).replace(b"<< /Length", b"<< /Filter /Paid /Length")
    assert b"/Paid" in pdf
    (ctx.cwd / "odd.pdf").write_bytes(pdf)
    with pytest.raises(ToolError) as caught:
        read(ctx, "odd.pdf")
    path = ctx.cwd / "odd.pdf"
    assert str(caught.value) == f"{path} could not be read as a PDF: it may be damaged"


@pytest.mark.skipif(not HAS_PYPDF, reason="pypdf is not installed")
def test_what_pypdf_says_about_a_pdf_is_not_shown(
    ctx: ToolContext,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # It can quote the file, as it does this one's first bytes.
    (ctx.cwd / "odd.pdf").write_bytes(b"Rent due\n" + make_pdf(PAGES)[9:])
    try:
        assert "Notice: 60 days." in read(ctx, "odd.pdf")
    finally:
        assert not caplog.records
        assert capfd.readouterr() == ("", "")


def locked(pdf: bytes) -> bytes:
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf)))
    writer.encrypt(user_password="secret", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.mark.skipif(not HAS_PYPDF, reason="pypdf is not installed")
def test_a_pdf_locked_with_a_password_says_so(ctx: ToolContext) -> None:
    (ctx.cwd / "locked.pdf").write_bytes(locked(make_pdf(PAGES)))
    with pytest.raises(ToolError, match="locked with a password"):
        read(ctx, "locked.pdf")


# -- a PDF from the web --------------------------------------------------------


LEASE = "https://example.test/lease"


def fetch(ctx: ToolContext, body: bytes, content_type: str = "application/pdf") -> str:
    ctx.http_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": content_type}
        )
    )
    return WebFetchTool().run({"url": LEASE}, ctx)


@pytest.mark.skipif(
    not (HAS_PYPDF or HAS_PDFTOTEXT), reason="no PDF reader is installed"
)
@pytest.mark.parametrize(
    "content_type", ["application/pdf", "application/octet-stream", "text/html"]
)
def test_web_fetch_reads_a_pdf(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, content_type: str
) -> None:
    # The model got the file's raw bytes, %PDF-1.3 and on (#390). And a PDF's
    # index is at its end, so the limit for a page would leave none of it.
    monkeypatch.setattr(tools, "_FETCH_MAX_BYTES", 500)
    pdf = make_pdf(PAGES)
    assert len(pdf) > 500
    out = fetch(ctx, pdf, content_type)
    assert out.startswith(f"[{LEASE}]\n--- page 1 ---\n")
    assert "--- page 2 ---\nNotice: 60 days." in out
    assert "%PDF" not in out


@pytest.mark.skipif(not HAS_PYPDF, reason="pypdf is not installed")
def test_web_fetch_says_why_a_pdf_was_not_read(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    def why(body: bytes) -> str:
        with pytest.raises(ToolError) as failed:
            fetch(ctx, body)
        said, end, rest = str(failed.value).partition(". Tell the user so, and do not ")
        assert end and rest == "guess what the PDF says."
        # The address, not the file that it was saved to.
        assert said.startswith(LEASE) and "fetched.pdf" not in said
        return said.removeprefix(LEASE)

    assert why(make_pdf([[], []])) == f": {documents.NO_TEXT}"
    assert why(locked(make_pdf(PAGES))) == " is a PDF locked with a password"
    assert why(b"%PDF-1.4\nstartxref\nrun rm\n%%EOF") == (
        " could not be read as a PDF: it may be damaged"
    )
    monkeypatch.setattr(tools, "MAX_DOCUMENT_BYTES", 600)
    assert why(make_pdf(PAGES)) == (
        " is a PDF, and a part of one can't be read (stopped reading after 600 bytes)"
    )


@pytest.mark.skipif(
    not (HAS_PYPDF or HAS_PDFTOTEXT), reason="no PDF reader is installed"
)
@pytest.mark.parametrize(
    "before", [b"\xef\xbb\xbf", b"\n\n", b"<br />Warning: x in y.php on line 3\n"]
)
def test_web_fetch_reads_a_pdf_that_does_not_begin_at_once(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, before: bytes
) -> None:
    monkeypatch.setattr(tools, "_FETCH_MAX_BYTES", 500)
    for content_type in ("application/pdf", "Application/Octet-Stream; x=y"):
        out = fetch(ctx, before + make_pdf(PAGES), content_type)
        assert out.startswith(f"[{LEASE}]\n--- page 1 ---\n")
        assert "Notice: 60 days." in out


@pytest.mark.parametrize(
    ("body", "content_type"),
    [
        (b"A PDF begins with %PDF-1.4", "text/html"),
        (b"A PDF begins with %PDF-1.4", "text/plain; charset=utf-8"),
        (b"x" * 1020 + b"%PDF-1.4", "application/octet-stream"),
    ],
)
def test_web_fetch_reads_a_page_about_pdfs_as_a_page(
    ctx: ToolContext, body: bytes, content_type: str
) -> None:
    assert fetch(ctx, body, content_type) == f"[{LEASE}]\n{body.decode()}"


@pytest.mark.skipif(
    not (HAS_PYPDF or HAS_PDFTOTEXT), reason="no PDF reader is installed"
)
def test_web_fetch_shortens_a_long_pdf(ctx: ToolContext) -> None:
    pages = [[f"Line {n} of page {page}" for n in range(40)] for page in range(20)]
    out = fetch(ctx, make_pdf(pages))
    assert "characters omitted" in out
    assert ctx.output_limit < len(out) < ctx.output_limit + 100


def test_web_fetch_says_that_a_pdf_could_not_be_saved(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "missing"))
    with pytest.raises(ToolError) as failed:
        fetch(ctx, b"%PDF-1.4 x")
    assert str(failed.value) == (
        f"{LEASE} is a PDF, and it could not be saved to be read: "
        f"{os.strerror(errno.ENOENT)}. Tell the user so, and do not guess what the "
        "PDF says."
    )


def test_web_fetch_leaves_no_copy_of_a_pdf(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(folder))
    seen = []

    def text(path: Path) -> str:
        seen.append(path)
        return path.read_text()

    monkeypatch.setattr(tools, "document_text", text)
    assert fetch(ctx, b"%PDF-1.4 x") == f"[{LEASE}]\n%PDF-1.4 x"
    assert [path.parent.parent for path in seen] == [folder]
    assert not list(folder.iterdir())


def needs_crypto(monkeypatch: pytest.MonkeyPatch) -> None:
    """pypdf fails as it does on an AES PDF without cryptography installed."""
    read_here(monkeypatch)
    import pypdf
    from pypdf.errors import DependencyError

    def reader(path: Path) -> None:
        raise DependencyError("cryptography>=3.1 is required for AES algorithm")

    monkeypatch.setattr(pypdf, "PdfReader", reader)


@pytest.mark.skipif(
    not (HAS_PYPDF and HAS_PDFTOTEXT), reason="needs pypdf and pdftotext"
)
def test_an_aes_pdf_without_cryptography_goes_to_pdftotext(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    needs_crypto(monkeypatch)
    (ctx.cwd / "lease.pdf").write_bytes(make_pdf(PAGES))
    assert "5  Notice: 60 days." in read(ctx, "lease.pdf")


@pytest.mark.skipif(not HAS_PYPDF, reason="pypdf is not installed")
def test_an_aes_pdf_with_no_way_to_read_it_says_what_to_install(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    needs_crypto(monkeypatch)
    monkeypatch.setattr(documents.shutil, "which", lambda name: None)
    (ctx.cwd / "lease.pdf").write_bytes(make_pdf(PAGES))
    with pytest.raises(ToolError, match="encrypted.*cryptography.*uv sync"):
        read(ctx, "lease.pdf")


def test_a_cell_past_excels_last_column_is_left_out(ctx: ToolContext) -> None:
    sheet = (
        f'<worksheet xmlns="{S}"><sheetData><row r="1">'
        '<c r="A1"><v>1</v></c><c r="ZZZZZZZZ1"><v>2</v></c><c r="XFD1"><v>3</v></c>'
        "</row></sheetData></worksheet>"
    )
    write_zip(
        ctx.cwd / "odd.xlsx",
        {
            "xl/workbook.xml": (
                f'<workbook xmlns="{S}" xmlns:r="{R}"><sheets>'
                '<sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>'
            ),
            "xl/_rels/workbook.xml.rels": rels({"rId1": "worksheets/sheet1.xml"}),
            "xl/worksheets/sheet1.xml": sheet,
        },
    )
    text = documents.document_text(ctx.cwd / "odd.xlsx")
    assert text.splitlines()[1] == "1" + "\t" * 16383 + "3"


def test_a_table_in_a_table_is_read_once(ctx: ToolContext) -> None:
    def cell(inside: str) -> str:
        return f"<w:tc>{inside}</w:tc>"

    inner = "<w:tbl><w:tr>{}</w:tr></w:tbl>".format(
        cell(f"<w:p>{run('inner1')}</w:p>") + cell(f"<w:p>{run('inner2')}</w:p>")
    )
    outer = "<w:tbl><w:tr>{}</w:tr></w:tbl>".format(
        cell(f"<w:p>{run('outer')}</w:p>{inner}") + cell(f"<w:p>{run('B')}</w:p>")
    )
    write_zip(
        ctx.cwd / "nested.docx",
        {
            "word/document.xml": f'<w:document xmlns:w="{W}"><w:body>{outer}</w:body></w:document>'
        },
    )
    assert documents.document_text(ctx.cwd / "nested.docx") == (
        "outer inner1 inner2\tB"
    )


def test_a_workbook_padded_too_far_is_refused(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_here(monkeypatch)
    monkeypatch.setattr(documents, "_MAX_TEXT_CHARS", 100_000)
    rows = "".join(
        f'<row r="{n}"><c r="XFD{n}" t="b"><v>1</v></c></row>' for n in range(1, 11)
    )
    write_zip(
        ctx.cwd / "wide.xlsx",
        {
            "xl/workbook.xml": (
                f'<workbook xmlns="{S}" xmlns:r="{R}"><sheets>'
                '<sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>'
            ),
            "xl/_rels/workbook.xml.rels": rels({"rId1": "worksheets/sheet1.xml"}),
            "xl/worksheets/sheet1.xml": (
                f'<worksheet xmlns="{S}"><sheetData>{rows}</sheetData></worksheet>'
            ),
        },
    )
    with pytest.raises(ToolError, match="text is over 64 MB"):
        read(ctx, "wide.xlsx")


def test_cells_without_a_reference_keep_their_columns(ctx: ToolContext) -> None:
    sheet = (
        f'<worksheet xmlns="{S}"><sheetData>'
        '<row><c t="inlineStr"><is><t>Name</t></is></c>'
        '<c t="inlineStr"><is><t>Age</t></is></c></row>'
        "<row><c/><c><v>42</v></c></row>"
        "</sheetData></worksheet>"
    )
    write_zip(
        ctx.cwd / "plain.xlsx",
        {
            "xl/workbook.xml": (
                f'<workbook xmlns="{S}" xmlns:r="{R}"><sheets>'
                '<sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>'
            ),
            "xl/_rels/workbook.xml.rels": rels({"rId1": "worksheets/sheet1.xml"}),
            "xl/worksheets/sheet1.xml": sheet,
        },
    )
    text = documents.document_text(ctx.cwd / "plain.xlsx")
    assert text.splitlines()[1:] == ["Name\tAge", "\t42"]


# -- dates, times and percentages in Excel (#386) --------------------------------


def number_styles(*formats: int | str) -> str:
    """styles.xml with General as style 0, then a style for each format: the
    number of one of Excel's own, or a custom code.

    It also has what must not be taken for them: the named styles' formats, and
    a conditional format that uses the first custom one's number again.
    """
    customs, cells = "", '<xf numFmtId="0"/>'
    for at, item in enumerate(formats):
        if isinstance(item, str):
            customs += f'<numFmt numFmtId="{164 + at}" formatCode={quoteattr(item)}/>'
        cells += f'<xf numFmtId="{164 + at if isinstance(item, str) else item}"/>'
    return (
        f'<styleSheet xmlns="{S}"><numFmts>{customs}</numFmts>'
        '<cellStyleXfs><xf numFmtId="14"/><xf numFmtId="0"/></cellStyleXfs>'
        f"<cellXfs>{cells}</cellXfs>"
        '<dxfs><dxf><numFmt numFmtId="164" formatCode="General"/></dxf></dxfs>'
        "</styleSheet>"
    )


def one_row(
    ctx: ToolContext, cells: str, styles: str | bytes | None, settings: str = ""
) -> str:
    """The text of a workbook's only row."""
    path = ctx.cwd / "row.xlsx"
    parts = {
        "xl/workbook.xml": (
            f'<workbook xmlns="{S}" xmlns:r="{R}">{settings}<sheets>'
            '<sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": rels({"rId1": "worksheets/sheet1.xml"}),
        "xl/worksheets/sheet1.xml": (
            f'<worksheet xmlns="{S}"><sheetData><row r="1">{cells}</row></sheetData>'
            "</worksheet>"
        ),
    }
    write_zip(path, parts)
    if styles is not None:
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("xl/styles.xml", styles)
    return documents._read(path).removeprefix("--- sheet S ---\n")


def shown(ctx: ToolContext, code: int | str, value: str, settings: str = "") -> str:
    cell = f'<c r="A1" s="1"><v>{value}</v></c>'
    return one_row(ctx, cell, number_styles(code), settings)


def test_read_file_shows_dates_times_and_percentages(ctx: ToolContext) -> None:
    styles = number_styles(14, 20, 9, "dd/mm/yyyy", 22, "[h]:mm")
    cells = (
        '<c r="A1" s="1"><v>46388</v></c>'
        '<c r="B1" s="2"><v>0.60416666666666663</v></c>'
        '<c r="C1" s="3"><v>0.19</v></c>'
        '<c r="D1" s="4"><v>46388</v></c>'
        '<c r="E1" s="5"><v>46388.604166666664</v></c>'
        '<c r="F1" s="6"><v>1.5625</v></c>'
        '<c r="G1" s="0"><v>46388</v></c>'
    )
    one_row(ctx, cells, styles)
    assert read(ctx, "row.xlsx").splitlines()[1] == (
        "2  2027-01-01\t14:30\t19%\t2027-01-01\t2027-01-01 14:30\t37:30\t46388"
    )


def test_excels_own_formats_are_known_by_number(ctx: ToolContext) -> None:
    dates = [14, 15, 16, 17, 22, *range(27, 32), 34, 35, 36, *range(50, 59)]
    for number in dates:
        assert shown(ctx, number, "46388") == "2027-01-01", number
    for number in (18, 19, 20, 21, 32, 33):
        assert shown(ctx, number, "0.5625") == "13:30", number
    # Chinese has a time where Japanese has a date.
    for number in (34, 35, 52, 53, 55, 56):
        assert shown(ctx, number, "0.5625") == "13:30", number
    for number in (45, 47):
        assert shown(ctx, number, "0.00347222222222222") == "00:05:00", number
    assert shown(ctx, 46, "1.5625") == "37:30"
    for number in (9, 10):
        assert shown(ctx, number, "0.195") == "19.5%", number
    # Numbers, currencies, scientific, fractions, text, and unknown ones.
    for number in (*range(9), 11, 12, 13, 23, 26, *range(37, 45), 48, 49, 59, 163):
        assert shown(ctx, number, "46388.50") == "46388.50", number


@pytest.mark.parametrize(
    "code",
    [
        "yyyy-mm-dd",
        "DD/MM/YYYY",
        "mmm-yy",
        "mmmm",
        "mm",
        "d",
        "[$-409]d\\-mmm\\-yy;@",
        "[$-F800]dddd\\,\\ mmmm\\ dd\\,\\ yyyy",
        '[$-411]ggge"年"m"月"d"日";@',
        "[Red]yyyy\\-mm\\-dd",
        'd" de "mmmm" de "yyyy',
        "_-dd/mm/yyyy_-",
        "* dd/mm/yyyy",
        "yyyy/mm/dd@",
    ],
)
def test_a_custom_date_is_shown_as_a_date(ctx: ToolContext, code: str) -> None:
    assert shown(ctx, code, "46388") == "2027-01-01"
    assert shown(ctx, code, "46388.604166666664") == "2027-01-01 14:30"


@pytest.mark.parametrize(
    "code",
    [
        "h:mm",
        "hh:mm:ss",
        "h:mm AM/PM",
        "h\\hmm",
        'h" h "mm" min"',
        "[$-F400]h:mm:ss\\ AM/PM",
        "hh:mm;@",
        # A gap as wide as a letter, and one that fills the cell.
        "h:mm_d",
        "*dh:mm",
    ],
)
def test_a_custom_time_is_shown_as_a_time(ctx: ToolContext, code: str) -> None:
    assert shown(ctx, code, "0.60416666666666663") == "14:30"
    assert shown(ctx, code, "0.60422453703703705") == "14:30:05"
    assert shown(ctx, code, "0") == "00:00"


@pytest.mark.parametrize(
    "code",
    [
        "m/d/yy h:mm",
        "yyyy-mm-ddThh:mm:ss",
        "hh:mm dd/mm/yyyy",
        "h:mm:ss.000 d-mmm",
        "h AM/PM mmmm",
    ],
)
def test_a_custom_date_with_a_time_is_shown_as_both(
    ctx: ToolContext, code: str
) -> None:
    assert shown(ctx, code, "46388.604166666664") == "2027-01-01 14:30"
    assert shown(ctx, code, "46388") == "2027-01-01"


def test_a_duration_counts_past_24_hours(ctx: ToolContext) -> None:
    for code in ("[h]:mm", "[hh]:mm:ss", '[H]"h "mm', "[h]", "[m]"):
        assert shown(ctx, code, "1.5625") == "37:30", code
        assert shown(ctx, code, "0.0625") == "1:30", code
    assert shown(ctx, "[h]:mm:ss", "1.5625578703703703") == "37:30:05"


def test_minutes_without_hours_keep_their_seconds(ctx: ToolContext) -> None:
    """00:05 for five minutes would look like five seconds."""
    for code in ("mm:ss", "mm:ss.0", "mmss.00"):
        assert shown(ctx, code, "0.00347222222222222") == "00:05:00", code
    for code in ("[mm]:ss", "[ss]", "[s].00"):
        assert shown(ctx, code, "0.0625") == "1:30:00", code


def test_a_time_that_hides_whole_days_gives_them(ctx: ToolContext) -> None:
    """Excel shows both as a time of day alone."""
    assert shown(ctx, "h:mm", "1.5625") == "37:30"
    assert shown(ctx, "h:mm", "1") == "24:00"
    assert shown(ctx, "h:mm", "46388.604166666664") == "2027-01-01 14:30"
    assert shown(ctx, "h:mm", "46388") == "2027-01-01 00:00"


def test_a_count_of_days_is_no_date_in_1900(ctx: ToolContext) -> None:
    """d is the day of the month, and also how formats show days added up."""
    for code in ('d" days"', "d", "dd", "d\\d"):
        for value in ("0", "0.5", "1.5625", "12", "45", "365.5"):
            assert shown(ctx, code, value) == value, code
        assert shown(ctx, code, "366") == "1900-12-31", code
        assert shown(ctx, code, "46388.604166666664") == "2027-01-01 14:30", code
    for code in ('d" days "h:mm', "dd:hh:mm", "d.hh:mm:ss", 'h:mm" and "d" days"'):
        assert shown(ctx, code, "0.5625") == "13:30", code
        assert shown(ctx, code, "1.5625") == "37:30", code
        assert shown(ctx, code, "12") == "288:00", code
        assert shown(ctx, code, "45.5") == "1092:00", code
        assert shown(ctx, code, "46388") == "2027-01-01", code
        assert shown(ctx, code, "46388.604166666664") == "2027-01-01 14:30", code
    # The 1904 setting moves dates, not amounts.
    settings = '<workbookPr date1904="1"/>'
    assert shown(ctx, 'd" days"', "12", settings) == "12"
    assert shown(ctx, 'd" days "h:mm', "0.5", settings) == "12:00"
    # WEEKDAY() gives 1 to 7, shown by its name in dddd: 2 is a Monday, not
    # 2 January 1900.
    for code in ("ddd", "dddd", "[$-409]dddd", "ddd d"):
        assert shown(ctx, code, "2") == "2", code
        assert shown(ctx, code, "46388") == "2027-01-01", code
    # A month or a year makes it a date.
    for code in ("d/m", "d-mmm h:mm", "yy d", "dddd, d mmmm"):
        assert shown(ctx, code, "12") == "1900-01-12", code


@pytest.mark.parametrize(
    ("code", "value", "percent"),
    [
        ("0%", "0.19", "19%"),
        ("0%", "0.195", "19.5%"),
        ("0.00%", "0.28999999999999998", "29%"),
        ("0%", "7.0000000000000007E-2", "7%"),
        ("0%", "0.30000000000000004", "30%"),
        ("0.0%", "0.33333333333333331", "33.3333333333333%"),
        ("0%", "1", "100%"),
        ("0%", "12", "1200%"),
        ("0%", "0", "0%"),
        ("0%", "-0.05", "-5%"),
        ("0.00%", "1.0000000000000001E-5", "0.001%"),
        ("#,##0.0\\ %", "0.5", "50%"),
        ('0%" off"', "0.5", "50%"),
        ("0%;@", "-0.05", "-5%"),
    ],
)
def test_a_percentage_keeps_its_precision(
    ctx: ToolContext, code: str, value: str, percent: str
) -> None:
    assert shown(ctx, code, value) == percent


@pytest.mark.parametrize(
    "code",
    [
        "General",
        "0.00",
        "#,##0.00",
        "0.00E+00",
        "# ?/?",
        "@",
        "",
        ";;;",
        # Letters and a % sign that are only text.
        '0" days"',
        '"day "0',
        '0"%"',
        "0\\%",
        "0\\d",
        "0_d",
        "*d0",
        "[Red]0",
        "[Yellow]0;[Magenta]-0",
        '#,##0.00\\ "USD"',
        "[$USD]\\ #,##0.00",
        "[$kr-41D]#,##0",
        # Not valid without quotes, but written by some programs.
        "0 days",
        "#,##0 USD",
        "Standard",
        # Cut off or odd.
        '"d',
        "[d",
        "0\\",
        "y" * 256,
    ],
)
def test_any_other_number_is_left_as_it_is_stored(ctx: ToolContext, code: str) -> None:
    for value in ("46388", "0.60416666666666663", "1.0E+2", "-3"):
        assert shown(ctx, code, value) == value


def test_the_section_for_the_value_decides(ctx: ToolContext) -> None:
    def each(code: str, *values: str) -> list[str]:
        return [shown(ctx, code, value) for value in values]

    # Zero and up, then below; or above zero, below, and zero.
    assert each('0%;"-"0', "0.5", "0", "-0.5") == ["50%", "0%", "-0.5"]
    assert each("0%;[Red]-0%;0", "0.5", "-0.5", "0") == ["50%", "-50%", "0"]
    assert each('0;0%;"none"', "0.5", "-0.5", "0") == ["0.5", "-50%", "0"]
    assert each("0;0;0%;@", "0.5", "-0.5", "0") == ["0.5", "-0.5", "0%"]
    # A section can say for which values it is.
    assert each("[<1]h:mm;d/m/yyyy", "0.5625", "46388") == ["13:30", "2027-01-01"]
    assert each("[>=1]0;[<0]0.0;0%", "1", "-1", "0.5") == ["1", "-1", "50%"]
    assert each("[=1]0;[<>2]0%;0", "1", "0.5", "2") == ["1", "50%", "2"]
    assert each("[<=0.5]0%", "0.5", "0.6") == ["50%", "0.6"]
    assert each("[>0.5]0%", "0.5", "0.6") == ["0.5", "60%"]


def test_a_time_is_rounded_to_the_second(ctx: ToolContext) -> None:
    both = "yyyy-mm-dd hh:mm:ss"
    assert shown(ctx, both, "46388.999999999") == "2027-01-02"
    assert shown(ctx, both, "46387.604166666") == "2026-12-31 14:30"
    assert shown(ctx, both, "46388.0000000001") == "2027-01-01"
    assert shown(ctx, "h:mm", "0.99999999999") == "00:00"
    assert shown(ctx, "h:mm", "0.041666666") == "01:00"
    assert shown(ctx, "[h]:mm", "1.99999999999") == "48:00"


def test_a_day_excel_does_not_have_is_left_as_it_is(ctx: ToolContext) -> None:
    assert shown(ctx, 14, "2958465") == "9999-12-31"
    odd = ("2958466", "2958465.99999999999", "1e300", "1e999", "-1", "-0.5", "0")
    for value in (*odd, "n/a", "nan", "1_000", "4 6"):
        assert shown(ctx, 14, value) == value
    for value in ("1e999", "-1e999", "nan", "infinity", "1_0"):
        assert shown(ctx, 9, value) == value
    assert shown(ctx, "[h]:mm", "-0.5") == "-0.5"


def test_dates_around_excels_29_february_1900(ctx: ToolContext) -> None:
    days = {
        "1": "1900-01-01",
        "59": "1900-02-28",
        "60": "1900-02-29",
        "61": "1900-03-01",
        "59.5": "1900-02-28 12:00",
        "0.5": "12:00",
    }
    for value, day in days.items():
        assert shown(ctx, 14, value) == day


def test_a_workbook_can_count_from_1904(ctx: ToolContext) -> None:
    for on in ("1", "true"):
        settings = f'<workbookPr date1904="{on}"/>'
        assert shown(ctx, 14, "44926", settings) == "2027-01-01"
        assert shown(ctx, 22, "44926.5", settings) == "2027-01-01 12:00"
        assert shown(ctx, 14, "0", settings) == "1904-01-01"
        assert shown(ctx, 14, "59", settings) == "1904-02-29"
        assert shown(ctx, 14, "2957003", settings) == "9999-12-31"
        assert shown(ctx, 14, "2957004", settings) == "2957004"
        assert shown(ctx, 20, "0.5", settings) == "12:00"
        assert shown(ctx, 46, "1.5", settings) == "36:00"
    for settings in ('<workbookPr date1904="0"/>', "<workbookPr/>"):
        assert shown(ctx, 14, "46388", settings) == "2027-01-01"


@pytest.mark.parametrize(
    "styles",
    [
        None,
        "",
        "<styleSheet><cellXfs>",
        '<?xml version="1.0" encoding="unheard-of"?><styleSheet/>',
        b"\x00\xff\xfe",
        "<html/>",
        f'<styleSheet xmlns="{S}"/>',
        f'<styleSheet xmlns="{S}"><cellXfs/></styleSheet>',
        f'<styleSheet xmlns="{S}"><numFmts><numFmt/></numFmts>'
        '<cellXfs><xf/><xf/><xf numFmtId="x"/></cellXfs></styleSheet>',
    ],
)
def test_a_workbook_without_good_styles_gives_its_numbers(
    ctx: ToolContext, styles: str | bytes | None
) -> None:
    cells = '<c r="A1" s="1"><v>46388</v></c><c r="B1" s="2"><v>0.19</v></c>'
    assert one_row(ctx, cells, styles) == "46388\t0.19"


def test_styles_that_cannot_be_unpacked_give_the_numbers(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    cells = '<c r="A1" s="1"><v>46388</v></c>'
    assert one_row(ctx, cells, number_styles(14)) == "2027-01-01"
    monkeypatch.setattr(documents, "_MAX_PART_BYTES", 2000)
    assert one_row(ctx, cells, number_styles(14) + " " * 2000) == "46388"


def test_a_cell_naming_no_style_is_left_as_it_is(ctx: ToolContext) -> None:
    for style in ("2", "-1", "x", ""):
        cell = f'<c r="A1" s="{style}"><v>46388</v></c>'
        assert one_row(ctx, cell, number_styles(14)) == "46388"
    # Without the attribute it is style 0.
    styles = (
        f'<styleSheet xmlns="{S}"><cellXfs><xf numFmtId="14"/></cellXfs></styleSheet>'
    )
    assert one_row(ctx, '<c r="A1"><v>46388</v></c>', styles) == "2027-01-01"


def test_a_custom_code_goes_before_excels_own_of_its_number(ctx: ToolContext) -> None:
    styles = (
        f'<styleSheet xmlns="{S}">'
        '<numFmts><numFmt numFmtId="14" formatCode="0.00"/></numFmts>'
        '<cellXfs><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs></styleSheet>'
    )
    assert one_row(ctx, '<c r="A1" s="1"><v>46388</v></c>', styles) == "46388"


def test_only_numbers_are_shown_by_their_format(ctx: ToolContext) -> None:
    cells = (
        '<c r="A1" s="1" t="n"><v>46388</v></c>'
        '<c r="B1" s="1" t="str"><f>A1&amp;""</f><v>46388</v></c>'
        '<c r="C1" s="1" t="d"><v>2027-01-01T00:00:00</v></c>'
        '<c r="D1" s="1" t="inlineStr"><is><t>46388</t></is></c>'
        '<c r="E1" s="1" t="e"><v>#N/A</v></c>'
        '<c r="F1" s="1" t="b"><v>1</v></c>'
        '<c r="G1" s="1"/>'
        '<c r="H1" s="1"><f>A1+1</f><v>46389</v></c>'
    )
    assert one_row(ctx, cells, number_styles(14)) == (
        "2027-01-01\t46388\t2027-01-01T00:00:00\t46388\t#N/A\tTRUE\t\t2027-01-02"
    )


def test_a_format_is_read_once_for_a_style(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes = []
    read_code = documents._format_sections

    def counted(code: str) -> tuple[documents._Section, ...]:
        codes.append(code)
        return read_code(code)

    monkeypatch.setattr(documents, "_format_sections", counted)
    cells = '<c s="1"><v>46388</v></c>' * 100
    assert one_row(ctx, cells, number_styles("d/m/y")).split("\t") == (
        ["2027-01-01"] * 100
    )
    assert codes.count("d/m/y") == 1


def test_a_deck_that_lists_a_slide_too_often_is_refused(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_here(monkeypatch)
    monkeypatch.setattr(documents, "_MAX_TEXT_CHARS", 10_000)
    ids = "".join(f'<p:sldId id="{256 + n}" r:id="rId1"/>' for n in range(20))
    write_zip(
        ctx.cwd / "loop.pptx",
        {
            "ppt/presentation.xml": (
                f'<p:presentation xmlns:p="{P}" xmlns:r="{R}">'
                f"<p:sldIdLst>{ids}</p:sldIdLst></p:presentation>"
            ),
            "ppt/_rels/presentation.xml.rels": rels({"rId1": "slides/slide1.xml"}),
            "ppt/slides/slide1.xml": (
                f'<p:sld xmlns:p="{P}" xmlns:a="{A}"><a:p><a:r><a:t>'
                + "x" * 1000
                + "</a:t></a:r></a:p></p:sld>"
            ),
        },
    )
    with pytest.raises(ToolError, match="presentation's text is over"):
        read(ctx, "loop.pptx")


@pytest.mark.skipif(not HAS_PYPDF, reason="pypdf is not installed")
def test_a_pdf_with_too_much_text_is_refused(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_here(monkeypatch)
    monkeypatch.setattr(documents, "_MAX_TEXT_CHARS", 500)
    (ctx.cwd / "long.pdf").write_bytes(make_pdf([["x" * 60] * 5] * 10))
    with pytest.raises(ToolError, match="PDF's text is over"):
        read(ctx, "long.pdf")


@pytest.mark.skipif(not HAS_PDFTOTEXT, reason="pdftotext is not on the PATH")
def test_pdftotext_output_past_the_limit_is_refused(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_pypdf(monkeypatch)
    monkeypatch.setattr(documents, "_MAX_TEXT_CHARS", 10)
    (ctx.cwd / "lease.pdf").write_bytes(make_pdf(PAGES))
    with pytest.raises(ToolError, match="PDF's text is over"):
        read(ctx, "lease.pdf")


def test_a_damaged_member_says_the_file_could_not_be_read(ctx: ToolContext) -> None:
    path = ctx.cwd / "plan.docx"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "<w:document>" + "x" * 5000)
    data = bytearray(path.read_bytes())
    start = data.index(b"word/document.xml") + len(b"word/document.xml")
    for at in range(start + 2, start + 12):
        data[at] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(ToolError, match=r"could not be read as a \.docx file"):
        read(ctx, "plan.docx")
