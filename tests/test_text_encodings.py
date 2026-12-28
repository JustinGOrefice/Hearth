"""Tests for files that are not plain UTF-8: UTF-16, a Windows code page, a byte
order mark, and damaged text (#389)."""

import codecs
import locale
from pathlib import Path
from typing import Any

import pytest

from hearth import tools
from hearth.tools import (
    EditFileTool,
    GrepTool,
    ReadFileTool,
    ReplaceInFilesTool,
    ToolContext,
    ToolError,
    WriteFileTool,
    _code_page,
    _decoded,
)


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    work = tmp_path / "work"
    work.mkdir()
    return ToolContext(cwd=work, memory_path=tmp_path / "home" / "memory.md")


@pytest.fixture(autouse=True)
def code_page(monkeypatch: pytest.MonkeyPatch, request: Any) -> None:
    """Read text that is not Unicode as cp1252, whatever this computer uses, or
    in the code page a test is given as a parameter."""
    page = getattr(request, "param", "cp1252")
    monkeypatch.setattr(tools, "_code_page", lambda: page)


def utf16(text: str, order: str = "le") -> bytes:
    mark = codecs.BOM_UTF16_LE if order == "le" else codecs.BOM_UTF16_BE
    return mark + text.encode(f"utf-16-{order}")


ROWS = "Name;Price\r\nJos\u00e9;5 \u20ac\r\nZo\u00eb;7 \u20ac\r\n"
# The same rows as each program saves them.
SAVED = {
    "utf-16-le": utf16(ROWS),
    "utf-16-be": utf16(ROWS, "be"),
    "cp1252": ROWS.encode("cp1252"),
    "utf-8-mark": codecs.BOM_UTF8 + ROWS.encode(),
    "utf-8": ROWS.encode(),
}
every_encoding = pytest.mark.parametrize("data", SAVED.values(), ids=SAVED.keys())

# "José" and "Zoë" in UTF-8, with one byte lost from the second.
DAMAGED = "Name\nJos\u00e9\n".encode() + b"Zo\xc3\n"
# Bytes that are no text Hearth knows.
UNKNOWN = {
    "damaged UTF-8": DAMAGED,
    "damaged UTF-8 with a mark": codecs.BOM_UTF8 + b"Name\nZo\xeb \xe9 \xe8\n",
    "UTF-32": codecs.BOM_UTF32_LE + "Name\n".encode("utf-32-le"),
    "UTF-32, big end first": codecs.BOM_UTF32_BE + "Name\n".encode("utf-32-be"),
    "UTF-16 cut in a character": utf16("Name\n\u65e5\u672c")[:-1],
    "UTF-16 with half an emoji": utf16("\u65e5\u672c") + b"\x3d\xd8",
    "a picture": b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR",
    "a picture with its NUL late": b"\xff\xd8" + b"Name\n" * 1000 + b"\0",
    "a byte cp1252 does not have": b"Name\nZo\xeb \x81\n",
}
every_unknown = pytest.mark.parametrize("data", UNKNOWN.values(), ids=UNKNOWN.keys())


# -- telling the encoding ------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "text", "codec", "mark"),
    [
        (b"", "", "utf-8", b""),
        (b"plain\r\n", "plain\r\n", "utf-8", b""),
        ("Zo\u00eb \U0001f600".encode(), "Zo\u00eb \U0001f600", "utf-8", b""),
        # As edit_file takes it: read_file and grep call it a binary file.
        (b"a\0b", "a\0b", "utf-8", b""),
        (codecs.BOM_UTF8 + b"Name", "Name", "utf-8", codecs.BOM_UTF8),
        (utf16("Zo\u00eb"), "Zo\u00eb", "utf-16-le", codecs.BOM_UTF16_LE),
        (utf16("Zo\u00eb", "be"), "Zo\u00eb", "utf-16-be", codecs.BOM_UTF16_BE),
        # Only the first mark is the file's.
        (utf16("\ufeffa"), "\ufeffa", "utf-16-le", codecs.BOM_UTF16_LE),
        # A file of only a mark, as Notepad saves an empty one.
        (codecs.BOM_UTF8, "", "utf-8", codecs.BOM_UTF8),
        (codecs.BOM_UTF16_LE, "", "utf-16-le", codecs.BOM_UTF16_LE),
        (codecs.BOM_UTF16_BE, "", "utf-16-be", codecs.BOM_UTF16_BE),
        (b"Zo\xeb \x80", "Zo\u00eb \u20ac", "cp1252", b""),
    ],
)
def test_text_is_told_from_its_bytes_and_gives_them_back(
    data: bytes, text: str, codec: str, mark: bytes
) -> None:
    known = _decoded(data)
    assert known is not None
    assert (known[0], *known[1]) == (text, codec, mark)
    assert known[1].encode(known[0]) == data


@every_unknown
def test_bytes_that_are_no_known_text_are_not_guessed_at(data: bytes) -> None:
    assert _decoded(data) is None


@pytest.mark.parametrize(
    ("code_page", "text"),
    [
        ("cp1252", "Viel Spa\u00df\u201c, sagte J\u00f6rg f\u00fcr alle"),
        ("cp1251", "\u0418\u0451 \u0438\u043c\u044f \u2014 \u0410\u043d\u043d\u0430"),
        ("cp932", "\u3068\u3042\u308b\u65e5\u672c\u8a9e\u306e\u6587"),
        ("cp936", "\u4e2d\u6587\u7684\u6587\u5b57\u5728\u8fd9\u91cc"),
        ("cp949", "\ud55c\uad6d\uc5b4 \ubb38\uc7a5\uc785\ub2c8\ub2e4"),
    ],
    indirect=["code_page"],
)
def test_a_pair_that_looks_like_utf8_does_not_hide_the_code_page(text: str) -> None:
    # Some of its bytes are a UTF-8 character by chance, as in nearly every
    # page of Chinese, Japanese or Korean.
    data = text.encode(tools._code_page())
    assert not data.decode(errors="ignore").isascii()
    known = _decoded(data)
    assert known is not None and known[0] == text


def test_a_file_with_as_much_good_utf8_as_bad_is_utf8() -> None:
    good = "Jos\u00e9 Zo\u00eb Ren\u00e9 ".encode()
    for bad in [b"\xff", b"\xff \xe9", b"\xff \xe9 \xe8"]:
        assert _decoded(good + bad) is None
    assert _decoded(good + b"\xe9 \xe9 \xe8 \xeb") is not None


@pytest.mark.parametrize("code_page", ["cp932"], indirect=True)
def test_a_code_page_with_two_bytes_to_a_character() -> None:
    known = _decoded("\u65e5\u672c\u8a9e,1\r\n".encode("cp932"))
    assert known is not None and known[0] == "\u65e5\u672c\u8a9e,1\r\n"
    # Written back, this one would be other bytes: cp932 has the sign twice.
    assert b"\xfa\x54".decode("cp932").encode("cp932") == b"\x81\xca"
    assert _decoded(b"\xfa\x54") is None
    assert _decoded(b"\x93") is None  # the first half of a character


@pytest.mark.parametrize(
    ("windows", "set_to", "page"),
    [
        (True, "cp1252", "cp1252"),
        (True, "cp932", "cp932"),
        (True, "cp65001", "cp1252"),  # UTF-8, which a setting of Windows chooses
        (True, "utf-8", "cp1252"),
        # Linux and WSL, where the locale says nothing about a file from Windows.
        (False, "UTF-8", "cp1252"),
        (False, "ISO-8859-2", "cp1252"),
    ],
)
def test_the_code_page_is_the_one_windows_is_set_to(
    monkeypatch: pytest.MonkeyPatch, windows: bool, set_to: str, page: str
) -> None:
    monkeypatch.setattr(tools, "_WINDOWS", windows)
    monkeypatch.setattr(locale, "getencoding", lambda: set_to)
    assert _code_page() == page  # imported here before it was replaced


# -- reading and searching -----------------------------------------------------


def read(ctx: ToolContext, path: str) -> str:
    return ReadFileTool().run({"path": path}, ctx)


def grep(ctx: ToolContext, pattern: str) -> str:
    return GrepTool().run({"pattern": pattern}, ctx)


@every_encoding
def test_a_file_reads_the_same_in_every_encoding(ctx: ToolContext, data: bytes) -> None:
    (ctx.cwd / "b.csv").write_bytes(data)
    assert read(ctx, "b.csv") == (
        "1  Name;Price\n2  Jos\u00e9;5 \u20ac\n3  Zo\u00eb;7 \u20ac"
    )
    assert grep(ctx, "Jos\u00e9") == "b.csv:2: Jos\u00e9;5 \u20ac"
    # The byte order mark was in front of the first line's text.
    assert grep(ctx, "^Name") == "b.csv:1: Name;Price"
    assert grep(ctx, "Price$") == "b.csv:1: Name;Price"


def test_a_damaged_file_is_shown_with_a_mark_for_each_bad_byte(
    ctx: ToolContext,
) -> None:
    (ctx.cwd / "c.txt").write_bytes(DAMAGED)
    assert read(ctx, "c.txt") == "1  Name\n2  Jos\u00e9\n3  Zo\ufffd"
    assert grep(ctx, "Jos\u00e9|Zo") == "c.txt:2: Jos\u00e9\nc.txt:3: Zo\ufffd"


@pytest.mark.parametrize("name", ["UTF-32", "UTF-32, big end first", "a picture"])
def test_a_file_with_a_nul_is_binary_unless_it_is_utf16(
    ctx: ToolContext, name: str
) -> None:
    (ctx.cwd / "x").write_bytes(UNKNOWN[name])
    with pytest.raises(ToolError, match="looks like a binary file"):
        read(ctx, "x")
    assert grep(ctx, ".").startswith("No matches in 0 files.")


def test_a_file_with_nothing_but_a_mark_is_empty(ctx: ToolContext) -> None:
    for data in [b"", codecs.BOM_UTF8, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE]:
        (ctx.cwd / "x.txt").write_bytes(data)
        assert read(ctx, "x.txt") == "(file has 0 lines; nothing at line 1)"
        assert grep(ctx, "").startswith("No matches in 1 file.")


def test_each_tool_ends_lines_where_it_did(ctx: ToolContext) -> None:
    # read_file takes a form feed and U+2028 as line ends, and grep does not.
    text = "a\rb\r\nc\x0cd\u2028e\nf"
    for data in [text.encode(), utf16(text)]:
        (ctx.cwd / "x.txt").write_bytes(data)
        assert read(ctx, "x.txt") == "1  a\n2  b\n3  c\n4  d\n5  e\n6  f"
        assert grep(ctx, "[abf]") == "x.txt:1: a\nx.txt:2: b\nx.txt:4: f"


# -- edit_file -----------------------------------------------------------------


def edit(ctx: ToolContext, path: str, old: str, new: str) -> str:
    return EditFileTool().run({"path": path, "old_text": old, "new_text": new}, ctx)


@every_encoding
def test_an_edit_changes_no_other_byte(ctx: ToolContext, data: bytes) -> None:
    known = _decoded(data)
    assert known is not None
    path = ctx.cwd / "b.csv"
    path.write_bytes(data)
    # Two lines, which the file has with Windows line endings.
    out = edit(ctx, "b.csv", "Jos\u00e9;5 \u20ac\nZo\u00eb", "Ren\u00e9;6 \u20ac\nIda")
    assert out.endswith("(1 replacement)")
    changed = ROWS.replace("Jos\u00e9;5", "Ren\u00e9;6").replace("Zo\u00eb", "Ida")
    assert path.read_bytes() == known[1].encode(changed)


def test_an_edit_may_have_the_mark_in_it(ctx: ToolContext) -> None:
    # As `cat` in bash shows the first line. read_file did too.
    path = ctx.cwd / "x.cs"
    for data in [codecs.BOM_UTF8 + b"using A;\n", utf16("using A;\n")]:
        path.write_bytes(data)
        edit(ctx, "x.cs", "\ufeffusing A;", "\ufeffusing B;")
        assert path.read_bytes() == data.replace(b"A", b"B")
        with pytest.raises(ToolError, match="old_text was not found"):
            edit(ctx, "x.cs", "\ufeff", "")


def test_an_edit_with_a_character_the_encoding_lacks_is_refused(
    ctx: ToolContext,
) -> None:
    path = ctx.cwd / "b.csv"
    for new, named in [
        ("5 \u2192 6", "'\u2192' (U+2192)"),
        ("5 \U0001f600", "'\U0001f600' (U+1F600)"),
        ("5\u202f\u20ac", "'\\u202f' (U+202F)"),  # looks like any other space
    ]:
        path.write_bytes(SAVED["cp1252"])
        with pytest.raises(ToolError) as error:
            edit(ctx, "b.csv", "5 \u20ac", new)
        assert str(error.value) == (
            f"the file is saved in the encoding cp1252, which has no {named}, so "
            "nothing was written. Write something else in its place, or leave it out"
        )
        assert path.read_bytes() == SAVED["cp1252"]
        path.write_bytes(SAVED["utf-16-le"])  # which has them all
        edit(ctx, "b.csv", "5 \u20ac", new)
        assert path.read_bytes() == utf16(ROWS.replace("5 \u20ac", new))


# A file in cp1252 with one accent.
NAMED = b"Name Zo\xeb\r\n"
# Text that cp1252 has bytes for, which Hearth would read as something else in
# that file, and the characters that do it. The first two pairs are a UTF-8
# character each, and one other accent does not outweigh it.
MISREAD = {
    "a quote after a sharp s": ("Spa\u00df\u201c", "'\u00df\u201c'"),
    "a no-break space after a capital": ("CAF\u00c9\u00a0: 3", "'\u00c9\\xa0'"),
    "a UTF-8 mark": ("\u00ef\u00bb\u00bfName", "'\u00ef\u00bb\u00bf'"),
    "a UTF-16 mark": ("\u00ff\u00feName", "'\u00ff\u00fe'"),
    "a NUL": ("Zo\u00eb\0", "'\\x00'"),
}
every_misread = pytest.mark.parametrize(
    ("text", "named"), MISREAD.values(), ids=MISREAD.keys()
)


@every_misread
def test_an_edit_that_could_not_be_read_again_is_refused(
    ctx: ToolContext, text: str, named: str
) -> None:
    path = ctx.cwd / "b.csv"
    path.write_bytes(NAMED)
    with pytest.raises(ToolError) as error:
        edit(ctx, "b.csv", "Name", text)
    assert str(error.value) == (
        f"the file is saved in the encoding cp1252, in which Hearth could not read "
        f"{named} again, so nothing was written. Write something else in its place, "
        "or leave it out"
    )
    assert path.read_bytes() == NAMED


def test_an_edit_can_have_such_a_pair_beside_enough_other_accents(
    ctx: ToolContext,
) -> None:
    path = ctx.cwd / "b.csv"
    path.write_bytes(SAVED["cp1252"])
    edit(ctx, "b.csv", "Name", "\u201eSpa\u00df\u201c")
    changed = ROWS.replace("Name", "\u201eSpa\u00df\u201c")
    assert path.read_bytes() == changed.encode("cp1252")
    assert "\u201eSpa\u00df\u201c;Price" in read(ctx, "b.csv")


@pytest.mark.parametrize("code_page", ["cp932"], indirect=True)
def test_an_edit_in_a_code_page_with_two_bytes_to_a_character(ctx: ToolContext) -> None:
    path = ctx.cwd / "b.csv"
    path.write_bytes("\u65e5\u672c,1\r\n".encode("cp932"))
    edit(ctx, "b.csv", "1", "\u8a9e")
    assert path.read_bytes() == "\u65e5\u672c,\u8a9e\r\n".encode("cp932")
    # The second byte of the one and the first of the other are a UTF-8 character.
    assert "\u3068\u3042".encode("cp932") == b"\x82\xc6\x82\xa0"
    edit(ctx, "b.csv", "\u8a9e", "\u3068\u3042")
    assert path.read_bytes() == "\u65e5\u672c,\u3068\u3042\r\n".encode("cp932")
    assert read(ctx, "b.csv") == "1  \u65e5\u672c,\u3068\u3042"


@pytest.mark.parametrize("name", ["utf-16-le", "cp1252"])
def test_half_an_emoji_is_refused_in_every_encoding(
    ctx: ToolContext, name: str
) -> None:
    path = ctx.cwd / "b.csv"
    path.write_bytes(SAVED[name])
    with pytest.raises(ToolError, match=r"U\+D83D in it, which is only half"):
        edit(ctx, "b.csv", "Name", "\ud83d")
    with pytest.raises(ToolError, match=r"U\+D83D in it, which is only half"):
        WriteFileTool().run({"path": "b.csv", "content": "\ud83d"}, ctx)
    assert path.read_bytes() == SAVED[name]


@every_unknown
def test_an_edit_of_bytes_that_are_no_known_text_says_so(
    ctx: ToolContext, data: bytes
) -> None:
    path = ctx.cwd / "c.txt"
    path.write_bytes(data)
    with pytest.raises(ToolError, match="is not valid UTF-8 .*nothing was changed"):
        edit(ctx, "c.txt", "Name", "Title")
    assert path.read_bytes() == data


def test_the_line_of_the_damage_is_named(ctx: ToolContext) -> None:
    (ctx.cwd / "c.txt").write_bytes(DAMAGED)
    with pytest.raises(ToolError) as error:
        edit(ctx, "c.txt", "Name", "Title")
    assert str(error.value) == (
        f"{ctx.cwd / 'c.txt'} is not valid UTF-8 (line 3 has the byte 0xC3), and "
        "Hearth can't tell what encoding it is in, so nothing was changed. Tell the "
        "user so"
    )


# -- write_file ----------------------------------------------------------------


def write(ctx: ToolContext, path: str, content: str) -> str:
    return WriteFileTool().run({"path": path, "content": content}, ctx)


@every_encoding
def test_new_contents_keep_the_encoding_and_line_endings(
    ctx: ToolContext, data: bytes
) -> None:
    known = _decoded(data)
    assert known is not None
    path = ctx.cwd / "b.csv"
    path.write_bytes(data)
    result = write(ctx, "b.csv", "Zo\u00eb\n9 \u20ac\n")
    assert result == f"Replaced {path} (2 lines)"
    assert path.read_bytes() == known[1].encode("Zo\u00eb\r\n9 \u20ac\r\n")


def test_unix_line_endings_are_kept_in_utf16(ctx: ToolContext) -> None:
    (ctx.cwd / "a.txt").write_bytes(utf16("a\nb\n"))
    write(ctx, "a.txt", "c\nd\n")
    assert (ctx.cwd / "a.txt").read_bytes() == utf16("c\nd\n")


def test_a_mark_in_the_new_contents_is_not_written_twice(ctx: ToolContext) -> None:
    path = ctx.cwd / "x.csv"
    path.write_bytes(codecs.BOM_UTF8 + b"Name\n")
    write(ctx, "x.csv", "\ufeffTitle\n")
    assert path.read_bytes() == codecs.BOM_UTF8 + b"Title\n"
    # The model can still ask for one where there is none.
    write(ctx, "y.csv", "\ufeffTitle\n")
    assert (ctx.cwd / "y.csv").read_bytes() == codecs.BOM_UTF8 + b"Title\n"


def test_contents_that_do_not_fit_are_written_as_utf8(ctx: ToolContext) -> None:
    path = ctx.cwd / "b.csv"
    path.write_bytes(SAVED["cp1252"])
    result = write(ctx, "b.csv", "Zo\u00eb \u2192 9\n")
    assert result == (
        f"Replaced {path} (1 lines). It was saved as cp1252, which has no "
        "'\u2192' (U+2192), so it is UTF-8 now"
    )
    assert path.read_bytes() == "Zo\u00eb \u2192 9\r\n".encode()


@every_misread
def test_contents_that_could_not_be_read_again_are_written_as_utf8(
    ctx: ToolContext, text: str, named: str
) -> None:
    path = ctx.cwd / "b.csv"
    path.write_bytes(NAMED)
    result = write(ctx, "b.csv", f"{text}\n")
    assert result == (
        f"Replaced {path} (1 lines). It was saved as cp1252, in which Hearth could "
        f"not read {named} again, so it is UTF-8 now"
    )
    assert path.read_bytes() == f"{text}\r\n".encode()


def test_a_file_without_a_known_encoding_is_written_as_utf8(ctx: ToolContext) -> None:
    big = SAVED["cp1252"] + b"x" * ReadFileTool.max_bytes  # read_file reads no more
    files = {"new": None, "empty": b"", "big": big, **UNKNOWN}
    for n, (name, data) in enumerate(files.items()):
        path = ctx.cwd / f"{n}.txt"
        if data is not None:
            path.write_bytes(data)
        verb = "Created" if data is None else "Replaced"
        result = write(ctx, path.name, "Zo\u00eb\n")
        assert result == f"{verb} {path} (1 lines)", name
        end = b"\r\n" if data and b"\r\n" in data else b"\n"
        assert path.read_bytes() == "Zo\u00eb".encode() + end, name


def test_a_csv_read_and_written_back_is_the_same_file(ctx: ToolContext) -> None:
    path = ctx.cwd / "b.csv"
    for data in SAVED.values():
        path.write_bytes(data)
        lines = [line[3:] for line in read(ctx, "b.csv").splitlines()]
        write(ctx, "b.csv", "\n".join(lines) + "\n")
        assert path.read_bytes() == data


# -- replace_in_files ----------------------------------------------------------


def rename(ctx: ToolContext, old: str = "old_name", path: str = ".") -> list[str]:
    args = {"old": old, "new": "new_name", "path": path}
    return ReplaceInFilesTool().run(args, ctx).splitlines()


def test_a_rename_names_the_files_it_left_alone(ctx: ToolContext) -> None:
    left = {
        "b.csv": b"old_name;Zo\xeb\r\n",
        "log.txt": utf16("run old_name\r\n"),
        "torn.txt": "old_name Jos\u00e9 ".encode() + b"\xc3\n",
        # Not named, as the name is not in them, or only in a longer one.
        "other.csv": b"Zo\xeb\n",
        "longer.csv": b"old_names Zo\xeb\n",
        "data.bin": b"\0old_name",
        "utf32.txt": "old_name".encode("utf-32"),
    }
    for name, data in left.items():
        (ctx.cwd / name).write_bytes(data)
    named = [
        "Left alone, not UTF-8: b.csv, log.txt. Change them with edit_file.",
        (
            "Left alone, not UTF-8, and Hearth can't tell the encoding: torn.txt. "
            "Tell the user so."
        ),
    ]
    (ctx.cwd / "a.py").write_text("old_name = 1\n")
    (ctx.cwd / "marked.py").write_bytes(codecs.BOM_UTF8 + b"old_name\r\n")
    assert rename(ctx) == [
        "Replaced old_name with new_name in 2 places in 2 files:",
        "a.py: 1",
        "marked.py: 1",
        *named,
    ]
    assert (ctx.cwd / "marked.py").read_bytes() == codecs.BOM_UTF8 + b"new_name\r\n"
    # Also when no other file has the name.
    with pytest.raises(ToolError) as error:
        rename(ctx)
    assert str(error.value) == (
        "old_name was not found in 2 files. " + " ".join(named).rstrip(".")
    )
    for name, data in left.items():
        assert (ctx.cwd / name).read_bytes() == data


def test_a_rename_names_only_the_first_files_it_left_alone(ctx: ToolContext) -> None:
    for n in range(23):
        (ctx.cwd / f"f{n:02}.csv").write_bytes(b"old_name Zo\xeb\n")
    (ctx.cwd / "z.py").write_text("old_name\n")
    names = ", ".join(f"f{n:02}.csv" for n in range(20))
    assert rename(ctx)[2:] == [
        f"Left alone, not UTF-8: {names}, ... and 3 more files. "
        "Change them with edit_file."
    ]


def test_a_file_in_a_hidden_folder_is_counted_and_not_named(ctx: ToolContext) -> None:
    (ctx.cwd / ".runs").mkdir()
    (ctx.cwd / ".runs" / "log.txt").write_bytes(utf16("old_name\n"))
    (ctx.cwd / "a.py").write_text("old_name\n")
    assert rename(ctx)[2:] == ["Left alone: 1 place in hidden folders."]


def test_a_refused_value_names_the_files_that_are_not_utf8(ctx: ToolContext) -> None:
    (ctx.cwd / "a.py").write_text("A = 10\nB = 10\n")
    (ctx.cwd / "b.csv").write_bytes(b"Zo\xeb;10\n")
    with pytest.raises(ToolError) as error:
        rename(ctx, "10")
    assert str(error.value).splitlines()[1:] == [
        "a.py:1: A = 10",
        "a.py:2: B = 10",
        "It is also in files that are not UTF-8: b.csv",
        "Change each line you mean with edit_file.",
    ]


def test_a_value_in_other_files_is_not_to_be_changed_there(ctx: ToolContext) -> None:
    (ctx.cwd / "a.py").write_text("A = 10\n")
    (ctx.cwd / "b.csv").write_bytes(b"Zo\xeb;10\n")
    # A name means the same in every file, and this may be another 10.
    assert rename(ctx, "10") == [
        "Replaced 10 with new_name in 1 place in 1 file:",
        "a.py: 1",
        "Left alone, not UTF-8: b.csv.",
    ]
    # With nothing changed, the model still needs to know how.
    with pytest.raises(ToolError) as error:
        rename(ctx, "10")
    assert str(error.value) == (
        "10 was not found in 1 file. Left alone, not UTF-8: b.csv. "
        "Change each line you mean with edit_file"
    )
    assert (ctx.cwd / "b.csv").read_bytes() == b"Zo\xeb;10\n"
