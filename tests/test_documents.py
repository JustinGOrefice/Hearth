"""PDF, Word, Excel and PowerPoint files: read by read_file (#165), and
written by no tool (#385).

The fixtures are built here: the Office files with zipfile, the PDF with the
benchmark's hand-written make_pdf.
"""

import importlib.util
import os
import re
import shutil
import zipfile
from pathlib import Path

import pytest

from hearth import documents
from hearth.bench.pdf import make_pdf
from hearth.tools import (
    EditFileTool,
    ReadFileTool,
    ReplaceInFilesTool,
    ToolContext,
    ToolError,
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


# -- PDF -----------------------------------------------------------------------

PAGES = [["Lease", "Rent is $1,450."], ["Notice: 60 days."], ["Deposit back in 30"]]


def no_pypdf(monkeypatch: pytest.MonkeyPatch) -> None:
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
    with pytest.raises(ToolError, match="could not be read as a PDF"):
        read(ctx, "bad.pdf")


@pytest.mark.skipif(not HAS_PYPDF, reason="pypdf is not installed")
def test_a_pdf_locked_with_a_password_says_so(ctx: ToolContext) -> None:
    from pypdf import PdfReader, PdfWriter

    plain = ctx.cwd / "plain.pdf"
    plain.write_bytes(make_pdf(PAGES))
    writer = PdfWriter(clone_from=PdfReader(plain))
    writer.encrypt(user_password="secret", algorithm="RC4-128")
    with (ctx.cwd / "locked.pdf").open("wb") as handle:
        writer.write(handle)
    with pytest.raises(ToolError, match="locked with a password"):
        read(ctx, "locked.pdf")


def needs_crypto(monkeypatch: pytest.MonkeyPatch) -> None:
    """pypdf fails as it does on an AES PDF without cryptography installed."""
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


def test_a_deck_that_lists_a_slide_too_often_is_refused(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    monkeypatch.setattr(documents, "_MAX_TEXT_CHARS", 500)
    (ctx.cwd / "long.pdf").write_bytes(make_pdf([["x" * 60] * 5] * 10))
    with pytest.raises(ToolError, match="PDF's text is over"):
        read(ctx, "long.pdf")


@pytest.mark.skipif(not HAS_PYPDF, reason="pypdf is not installed")
def test_a_pdf_that_reads_too_slowly_is_stopped(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(documents, "_PDF_SECONDS", -1)
    (ctx.cwd / "lease.pdf").write_bytes(make_pdf(PAGES))
    with pytest.raises(ToolError, match="took over"):
        read(ctx, "lease.pdf")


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
