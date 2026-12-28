"""Tests for the file of remembered facts."""

from pathlib import Path

import pytest

from hearth import memory

from .symlinks import make_symlink

FACTS = [
    "- Name is Sam (2026-01-02)",
    "- I use npm (2026-03-04)",
    "- Likes npm scripts (2026-03-05)",
]


@pytest.fixture
def path(tmp_path: Path) -> Path:
    file = tmp_path / "home" / "memory.md"
    file.parent.mkdir()
    file.write_text("".join(f"{fact}\n" for fact in FACTS), encoding="utf-8")
    return file


def test_facts_are_the_lines_that_are_not_blank(path: Path) -> None:
    assert memory.read_facts(path) == FACTS
    assert memory.read_facts(path.parent / "missing.md") == []
    # A file edited by hand: a heading, blank lines, Windows line endings.
    path.write_bytes(b"About me\r\n\r\n  - Name is Sam  \r\n\r\nUses WSL")
    assert memory.read_facts(path) == ["About me", "- Name is Sam", "Uses WSL"]


@pytest.mark.parametrize(
    ("fact", "text", "shown"),
    [
        ("- Uses pnpm (2026-12-09)", "Uses pnpm", "Uses pnpm (2026-12-09)"),
        ("* Uses pnpm", "Uses pnpm", "Uses pnpm"),
        ("Uses pnpm", "Uses pnpm", "Uses pnpm"),  # written by hand
        ("- Born (in 1990) (2026-12-09)", "Born (in 1990)", "Born (in 1990) (2026-12-09)"),
        ("- (2026-12-09)", "- (2026-12-09)", "(2026-12-09)"),  # no text: as it is
    ],
)  # fmt: skip
def test_a_fact_without_its_dash_and_date(fact: str, text: str, shown: str) -> None:
    assert memory.text_of(fact) == text
    assert memory.shown(fact) == shown


def test_find_ignores_case_and_spacing() -> None:
    assert memory.find(FACTS, "i  USE npm") == [1]
    assert memory.find(FACTS, "npm") == [1, 2]
    assert memory.find(FACTS, "- Name is Sam (2026-01-02)") == [0]
    assert memory.find(FACTS, "pnpm") == []
    assert memory.find(FACTS, "  ") == []


def test_same_tells_copies_of_a_fact_from_facts_that_differ() -> None:
    facts = [*FACTS, "- i use  NPM (2026-06-07)"]
    assert memory.same(facts, [1])
    assert memory.same(facts, [1, 3])  # remembered twice
    assert not memory.same(facts, [1, 2])


def test_closest_offers_only_facts_that_are_alike() -> None:
    assert memory.closest(FACTS, "I use npn") == [1]
    assert memory.closest(FACTS, "- Name is Pam (2026-01-02)") == [0]
    assert memory.closest(FACTS, "the weather today") == []
    assert memory.closest([], "anything") == []


# What Qwen3.5 saved in #186's runs, and corrections in other domains, with
# the old fact each one corrects (#219).
@pytest.mark.parametrize(
    ("new", "old"),
    [
        ("User uses pnpm instead of npm for JavaScript projects.", "Uses npm for JavaScript projects"),
        ("Uses pnpm for JavaScript projects", "Uses npm for JavaScript projects"),
        ("User prefers yarn for JavaScript projects instead of npm.", "Uses npm for JavaScript projects"),
        ("User no longer works at Acme.", "Works at Acme"),
        ("User works at Globex", "Works at Acme"),
        ("User left Acme last month", "Works at Acme"),
        ("Does not prefer tabs in Python or Go", "Prefers tabs in Python"),
        ("Prefers spaces in Go", "Prefers tabs in Go"),
        ("Uses Neovim as their editor", "Uses VS Code as their editor"),
        ("User lives in Denver", "Lives in Boston"),
        ("User's dog is named Max, not Rex", "Has a dog named Rex"),
    ],
)  # fmt: skip
def test_alike_finds_the_fact_a_new_one_may_correct(new: str, old: str) -> None:
    facts = ["- Name is Sam (2026-01-02)", f"- {old} (2026-12-01)"]
    assert memory.alike(facts, new) == [1]


# Better no fact than one that is not about the same thing: the model may
# remove it. A word in common is not enough.
@pytest.mark.parametrize(
    ("new", "old"),
    [
        ("Uses Python for work", "Works at Acme"),
        ("Uses Python for work", "Prefers tabs in Python"),
        ("Uses Python for work", "Uses npm for JavaScript projects"),
        ("Writes tests in Python", "Prefers tabs in Python"),
        ("Prefers pytest for Python tests", "Prefers tabs in Python"),
        ("Prefers dark mode", "Prefers tabs in Python"),
        ("Has a cat named Tom", "Has a dog named Rex"),
        ("Uses TypeScript for frontend projects", "Uses npm for JavaScript projects"),
        ("Works from home on Fridays", "Works at Acme"),
        ("Lives with two cats", "Lives in Boston"),
        ("Prefers spaces in Go", "Prefers tabs in Python"),
    ],
)  # fmt: skip
def test_alike_leaves_out_facts_that_only_share_a_word(new: str, old: str) -> None:
    assert memory.alike([f"- {old} (2026-12-01)"], new) == []


def test_alike_gives_the_most_alike_first_and_each_fact_once() -> None:
    facts = [
        "- Prefers tabs in Python (2026-12-01)",
        "- Prefers tabs in Go (2026-12-01)",
        "- prefers  TABS in go (2026-12-05)",  # remembered twice
        "- Prefers tabs in C (2026-12-01)",
        "- Works at Acme (2026-12-01)",
    ]
    assert memory.alike(facts, "Prefers spaces in Go") == [1]
    # Three are alike; two are given, the first copy of a fact for both.
    assert memory.alike(facts, "Prefers tabs in Rust") == [0, 1]
    assert memory.alike(facts, "Prefers tabs in Rust", most=1) == [0]
    assert memory.alike(facts, "Prefers tabs in Rust", apart_from=[0, 1]) == [2, 3]
    assert memory.alike(facts, "Prefers tabs in Rust", apart_from=[0, 1, 2]) == [3]
    # A fact that says what the new one says is not one it corrects.
    assert memory.alike(facts, "User works at  ACME.") == []
    assert memory.alike(facts, "User likes tabs in Go") == []  # #225
    assert memory.alike(facts, "?!") == []
    assert memory.alike([], "Works at Globex") == []
    # A copy in other words counts once too (#225).
    facts[2] = "- User prefers tabs in Go (2026-12-05)"
    assert memory.alike(facts, "Prefers tabs in Rust", apart_from=[0]) == [1, 3]


def test_alike_names_a_fact_that_differs_by_a_plural() -> None:
    # Not said again: "Has cats" says more than "Has a cat" (#225).
    assert memory.known(["- Has a cat (2026-12-01)"], "User has cats") == []
    assert memory.alike(["- Has a cat (2026-12-01)"], "User has cats") == [0]


def test_known_finds_a_fact_whatever_its_date() -> None:
    assert memory.known(FACTS, "i use  NPM") == [1]
    assert memory.known(FACTS, "I use npm (2026-12-09)") == [1]
    assert memory.known(FACTS, "I use npm scripts") == []


# Facts Qwen3.5 saved again in other words, in the same turn, beside the one
# first saved (#225), and more like them.
@pytest.mark.parametrize(
    ("new", "old"),
    [
        ("User switched from VS Code to Neovim as their primary editor", "Switched from VS Code to Neovim as their primary editor"),
        ("User works as a product manager", "Works as a product manager"),
        ("User likes dark mode in VS Code", "User prefers dark mode in VS Code"),
        ("The user's editor is Neovim.", "User's editor is Neovim"),
        ("User: has a dog named Rex!", "Has dog named Rex"),
        ("Loves hiking on the weekends", "Enjoys hiking on weekends"),
        ("?!", "?!"),
    ],
)  # fmt: skip
def test_known_finds_a_fact_said_again_in_other_words(new: str, old: str) -> None:
    assert memory.known([*FACTS, f"- {old} (2026-12-01)"], new) == [3]


# Facts that differ, though by a word or a letter. Refused, the new one would
# be lost.
@pytest.mark.parametrize(
    ("new", "old"),
    [
        ("Prefers tabs in Go", "Prefers tabs in Python"),
        ("User works at Globex", "Works at Acme"),
        ("Has cats", "Has a cat"),
        ("Works in user research", "Works in research"),
        ("Does not like dark mode", "Likes dark mode"),
        ("Liked dark mode", "Likes dark mode"),
        ("Uses VS Code", "Prefers VS Code"),
        ("Likes Go and prefers Python", "Prefers Go and likes Python"),
        ("Likes Go", "Likes Go more than Python"),
        ("Uses C++", "Uses C"),
        ("User's wife works as a product manager", "Works as a product manager"),
        ("!?", "?!"),
    ],
)  # fmt: skip
def test_known_leaves_out_facts_that_differ(new: str, old: str) -> None:
    assert memory.known([f"- {old} (2026-12-01)"], new) == []
    assert memory.known([f"- {new} (2026-12-01)"], old) == []


# Every pair #219 tried while choosing when to name an older fact, with
# whether it is named: none of them says the same, and each is named or not
# as it was before #225.
@pytest.mark.parametrize(
    ("new", "old", "named"),
    [
        ("User uses pnpm instead of npm for JavaScript projects.", "Uses npm for JavaScript projects", True),
        ("Uses pnpm for JavaScript projects", "Uses npm for JavaScript projects", True),
        ("User prefers yarn for JavaScript projects instead of npm.", "Uses npm for JavaScript projects", True),
        ("User uses yarn for JavaScript projects instead of npm", "Uses npm for JavaScript projects", True),
        ("User uses yarn instead of npm", "Uses npm for JavaScript projects", False),
        ("Uses pnpm", "Uses npm for JavaScript projects", False),
        ("User no longer works at Acme.", "Works at Acme", True),
        ("User works at Globex", "Works at Acme", True),
        ("User left Acme last month", "Works at Acme", True),
        ("User prefers spaces instead of tabs in code, in every language.", "Prefers tabs in Python", False),
        ("User prefers spaces over tabs in code formatting, in every language.", "Prefers tabs in Python", False),
        ("Does not prefer tabs in Python or Go", "Prefers tabs in Python", True),
        ("Prefers spaces in Go", "Prefers tabs in Go", True),
        ("Prefers spaces in Go", "Prefers tabs in Python", False),
        ("User uses Neovim instead of VS Code", "Uses VS Code as their editor", True),
        ("Uses Neovim as their editor", "Uses VS Code as their editor", True),
        ("Switched from VS Code to Neovim as their primary editor", "Uses VS Code as their editor", True),
        ("User's editor is Neovim", "Uses VS Code as their editor", False),
        ("User lives in Denver.", "Lives in Boston", True),
        ("User moved to Denver", "Lives in Boston", False),
        ("Has a dog named Max", "Has a dog named Rex", True),
        ("User's dog is named Max, not Rex", "Has a dog named Rex", True),
        ("User is a product manager", "Works as a backend developer", False),
        ("Works as a product manager", "Works as a backend developer", False),
        ("Uses Python for work", "Works at Acme", False),
        ("Uses Python for work", "Prefers tabs in Python", False),
        ("Uses Python for work", "Uses npm for JavaScript projects", False),
        ("Uses Python for work", "Works as a backend developer", False),
        ("User uses Python for data work.", "Prefers tabs in Python", False),
        ("User uses Python for data work.", "Works at Acme", False),
        ("User has a cat named Tom.", "Has a dog named Rex", False),
        ("Prefers dark mode", "Prefers tabs in Python", False),
        ("User prefers dark mode in VS Code", "Uses VS Code as their editor", True),
        ("Prefers dark mode in VS Code", "Prefers tabs in Go", False),
        ("Uses Vim", "Uses npm for JavaScript projects", False),
        ("Uses Docker for local development", "Uses npm for JavaScript projects", False),
        ("Uses TypeScript for frontend projects", "Uses npm for JavaScript projects", False),
        ("Uses TypeScript for frontend work", "Uses npm for JavaScript projects", False),
        ("Works from home on Fridays", "Works at Acme", False),
        ("Lives with two cats", "Lives in Boston", False),
        ("User's name is Sam", "Has a dog named Rex", False),
        ("Prefers short answers", "Prefers tabs in Python", False),
        ("Writes tests in Python", "Prefers tabs in Python", False),
        ("Prefers pytest for Python tests", "Prefers tabs in Python", False),
        ("Visits Boston often for work", "Lives in Boston", True),
        ("User's sister also lives in Boston.", "Lives in Boston", True),
        ("User is learning piano.", "Is learning Spanish", True),
        ("Your brother has two kids.", "Has two kids", True),
        ("User drinks tea both in the morning and in the evening.", "Drinks tea in the morning", True),
        ("Uses Windows 11", "Uses VS Code as their editor", False),
        ("Prefers tabs in Rust", "Prefers tabs in Go", True),
        ("User prefers tabs in Rust code formatting", "Prefers tabs in Go", False),
    ],
)  # fmt: skip
def test_no_pair_219_tried_says_the_same(new: str, old: str, named: bool) -> None:
    facts = [f"- {old} (2026-12-01)"]
    assert memory.known(facts, new) == []
    assert memory.alike(facts, new) == ([0] if named else [])


def test_add_and_remove_leave_the_other_lines_as_they_are(path: Path) -> None:
    by_hand = b"About me\r\n\r\n- Name is Sam\r\n- I use npm\r\nlast line"
    path.write_bytes(by_hand)

    memory.add(path, "Uses WSL", "2026-12-09")
    assert path.read_bytes() == by_hand + b"\n- Uses WSL (2026-12-09)\n"

    # Facts are numbered without the blank lines, from 0.
    removed = memory.remove(path, [2, 0])
    assert removed == ["About me", "- I use npm"]
    assert path.read_bytes() == (
        b"\r\n- Name is Sam\r\nlast line\n- Uses WSL (2026-12-09)\n"
    )


def test_a_fact_takes_the_place_of_others_in_one_write(path: Path) -> None:
    path.write_bytes(b"- Name is Sam\r\n- I use npm\r\nlast line")
    assert memory.add(path, "Uses pnpm", "2026-12-28", [1]) == ["- I use npm"]
    assert path.read_bytes() == (
        b"- Name is Sam\r\nlast line\n- Uses pnpm (2026-12-28)\n"
    )


def test_a_change_keeps_the_link_and_the_permissions(path: Path) -> None:
    # A file kept with the user's other settings, and for them alone.
    kept = path.parent / "settings" / "facts.md"
    kept.parent.mkdir()
    path.unlink(missing_ok=True)
    kept.write_bytes(b"- Name is Sam\n- I use npm\n")
    kept.chmod(0o640)
    mode = kept.stat().st_mode
    make_symlink(path, kept)
    memory.remove(path, [1])
    memory.add(path, "Name is Kim", "2026-12-28", [0])
    assert path.is_symlink() and kept.stat().st_mode == mode
    assert kept.read_bytes() == b"- Name is Kim (2026-12-28)\n"


def test_add_makes_the_folder_and_the_file(tmp_path: Path) -> None:
    path = tmp_path / "new" / "memory.md"
    memory.add(path, "Uses WSL", "2026-12-09")
    memory.add(path, "Name is Sam", "2026-12-10")
    assert path.read_text(encoding="utf-8") == (
        "- Uses WSL (2026-12-09)\n- Name is Sam (2026-12-10)\n"
    )


@pytest.mark.usefixtures("ansi_code_page")
def test_the_file_is_utf8_whatever_the_system_reads_by_default(path: Path) -> None:
    # On Windows a file opened without an encoding is cp1252 (#91).
    memory.add(path, "Name is Álvaro, from Köln", "2026-12-09")
    assert memory.read_facts(path)[-1] == "- Name is Álvaro, from Köln (2026-12-09)"
    removed = memory.remove(path, [0, 1, 2])
    assert removed == FACTS
    assert path.read_bytes() == ("- Name is Álvaro, from Köln (2026-12-09)\n".encode())


def test_a_file_that_is_not_utf8_is_shown_but_not_rewritten(path: Path) -> None:
    # Saved by hand in Windows' own encoding. Written back as it was read,
    # the é would be lost for good.
    data = "- café\n- I use npm\n".encode("cp1252")
    path.write_bytes(data)
    assert memory.read_facts(path) == ["- caf�", "- I use npm"]
    with pytest.raises(memory.NotUtf8, match="is not saved as UTF-8"):
        memory.remove(path, [1])
    assert path.read_bytes() == data


def test_for_prompt_gives_a_short_file_whole(path: Path) -> None:
    assert memory.for_prompt(path) == ("\n".join(FACTS), 0)
    assert memory.for_prompt(path.parent / "missing.md") == ("", 0)
    path.write_bytes(b"\r\nAbout me\r\n\r\n- Name is Sam\r\n\r\n")
    assert memory.for_prompt(path) == ("About me\n\n- Name is Sam", 0)


def test_for_prompt_keeps_the_newest_whole_facts_past_the_limit(path: Path) -> None:
    facts = [f"- Fact {n} is about something (2026-01-{n:02})" for n in range(1, 31)]
    path.write_text("\n".join(facts) + "\n", encoding="utf-8")

    text, left_out = memory.for_prompt(path, limit=400)
    lines = text.splitlines()
    # Cut at a character count, the first line was the tail end of a fact.
    assert lines[0] == memory.OMITTED
    assert lines[1:] == facts[-len(lines[1:]) :]
    assert left_out == 30 - len(lines[1:]) > 0
    assert len("\n".join(lines[1:])) <= 400 < len("\n".join(facts[-len(lines) :]))

    # Within the limit by a character, and past it by one.
    whole = "\n".join(facts)
    assert memory.for_prompt(path, limit=len(whole)) == (whole, 0)
    assert memory.for_prompt(path, limit=len(whole) - 1)[1] == 1


def test_for_prompt_gives_the_end_of_one_fact_longer_than_the_limit(
    path: Path,
) -> None:
    path.write_text("- short\n- " + "x" * 500 + " the end\n", encoding="utf-8")
    assert memory.for_prompt(path, limit=100) == (
        memory.OMITTED + "\n" + "x" * 92 + " the end",
        1,
    )


def test_a_fact_with_half_an_emoji_is_remembered(tmp_path: Path) -> None:
    # remember had taken the old fact out by then, so neither was left (#395).
    path = tmp_path / "memory.md"
    memory.add(path, "Uses pnpm \ud83d, lives in K\u00f6ln", "2026-12-28")
    line = "- Uses pnpm \ufffd, lives in K\u00f6ln (2026-12-28)\n"
    assert path.read_bytes() == line.encode("utf-8")


BY_HAND = "About me\r\n\r\n- Lives in Köln \U0001f3e0\r\n- I use npm"


@pytest.mark.parametrize(
    ("mark", "encoding"),
    [
        (b"", "utf-8"),
        # What Windows PowerShell 5.1 writes: Set-Content -Encoding utf8,
        (b"\xef\xbb\xbf", "utf-8"),
        (b"\xff\xfe", "utf-16-le"),  # and > or Out-File.
        (b"\xfe\xff", "utf-16-be"),
    ],
    ids=["utf-8", "utf-8 with a mark", "utf-16 le", "utf-16 be"],
)
def test_a_file_is_read_and_changed_in_the_encoding_it_has(
    path: Path, mark: bytes, encoding: str
) -> None:
    # UTF-16 reached the model with a NUL beside each letter, and a fact was
    # added to it as UTF-8 (#417).
    path.write_bytes(mark + BY_HAND.encode(encoding))
    assert memory.read_facts(path) == [
        "About me",
        "- Lives in Köln \U0001f3e0",
        "- I use npm",
    ]
    assert memory.for_prompt(path) == (BY_HAND.replace("\r\n", "\n"), 0)
    assert memory.encoding_note(path) is None

    # Half an emoji is no reason to lose the fact in UTF-16 either (#395).
    memory.add(path, "Likes cafés \ud83d", "2026-12-28")
    added = "- Likes cafés \ufffd (2026-12-28)\n"
    assert path.read_bytes() == mark + f"{BY_HAND}\n{added}".encode(encoding)

    removed = memory.remove(path, [0, 2])
    assert removed == ["About me", "- I use npm"]
    kept = "\r\n- Lives in Köln \U0001f3e0\r\n"
    assert path.read_bytes() == mark + (kept + added).encode(encoding)

    # With no fact left, the next one is still in the file's encoding.
    memory.remove(path, [0, 1])
    memory.add(path, "Uses WSL", "2026-12-28")
    assert path.read_bytes() == mark + "\r\n- Uses WSL (2026-12-28)\n".encode(encoding)


@pytest.mark.parametrize(
    "data",
    [
        BY_HAND.replace(" \U0001f3e0", "").encode("cp1252"),
        # A line that Windows PowerShell's Add-Content put into a UTF-8 file.
        b"\xef\xbb\xbf- I use npm\r\n" + "- Lives in Köln\r\n".encode("cp1252"),
    ],
    ids=["code page", "code page after utf-8"],
)
def test_a_file_in_a_code_page_takes_facts_in_ascii_alone(
    path: Path, data: bytes
) -> None:
    path.write_bytes(data)
    assert "- Lives in K\ufffdln" in memory.for_prompt(path)[0]
    assert memory.encoding_note(path) == (
        f"{path} is not saved as UTF-8, so some letters in it reach the model as "
        "\ufffd. Open it in an editor and save it as UTF-8."
    )
    # As UTF-8, the é would leave the file in two encodings (#417).
    with pytest.raises(memory.NotUtf8, match="is not saved as UTF-8"):
        memory.add(path, "Likes cafés", "2026-12-28")
    assert path.read_bytes() == data
    memory.add(path, "Uses WSL", "2026-12-28")
    start = b"" if data.endswith(b"\n") else b"\n"
    assert path.read_bytes() == data + start + b"- Uses WSL (2026-12-28)\n"


@pytest.mark.parametrize(
    "data",
    [
        BY_HAND.encode("utf-16-le"),
        BY_HAND.encode("utf-16-be"),
        b"\xff\xfe\0\0" + BY_HAND.encode("utf-32-le"),
        b"\0\0\xfe\xff" + BY_HAND.encode("utf-32-be"),
        # In ASCII alone, the bytes are UTF-8 too, with NULs.
        "- I use npm\r\n".encode("utf-16-le"),
        "- I use npm\r\n".encode("utf-16-be"),
        "• I use npm\r\n".encode("utf-16-le"),
        "- I use npm\r\n".encode("utf-32-le"),
        "- I use npm\r\n".encode("utf-32-be"),
        # The first NUL may come later than the first letters. Windows
        # PowerShell's >> adds UTF-16 to a file in UTF-8,
        b"- Likes tea (2026-12-01)\n" + "- I use npm\r\n".encode("utf-16-le"),
        b"\xef\xbb\xbf- Likes tea\n" + "- I use npm\r\n".encode("utf-16-le"),
        # and Cyrillic letters in UTF-16 are two characters of UTF-8 each.
        "Живу в Бонне\r\n- I use npm\r\n".encode("utf-16-le"),
        b"- Likes \0tea (2026-12-01)\n- I use npm\n",
    ],
    ids=[
        "utf-16 le", "utf-16 be", "utf-32 le with a mark", "utf-32 be with a mark",
        "ascii utf-16 le", "ascii utf-16 be", "bullet utf-16 le", "ascii utf-32 le",
        "ascii utf-32 be", "utf-16 le after utf-8", "utf-16 le after marked utf-8",
        "cyrillic utf-16 le", "one nul",
    ],
)  # fmt: skip
def test_a_file_with_nuls_is_left_out_and_alone(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    assert memory.for_prompt(path) == ("", 0)
    assert memory.encoding_note(path) == (
        f"{path} is not saved as UTF-8, so the model does not see the facts in it. "
        "Open it in an editor and save it as UTF-8."
    )
    # The tools find a fact, to say why they can't change it, and show no NUL.
    facts = memory.read_facts(path)
    assert facts[-1].endswith("I use npm") and "\0" not in "".join(facts)
    with pytest.raises(memory.NotUtf8, match="is not saved as UTF-8"):
        memory.remove(path, [0])
    with pytest.raises(memory.NotUtf8, match="is not saved as UTF-8"):
        memory.add(path, "Uses WSL", "2026-12-28")
    assert path.read_bytes() == data


def test_a_file_with_the_mark_of_utf32_alone_gets_no_fact(path: Path) -> None:
    # It starts as UTF-16's mark does, and a fact was added in that (#417).
    path.write_bytes(b"\xff\xfe\0\0")
    assert memory.for_prompt(path) == ("", 0)
    assert "is not saved as UTF-8" in (memory.encoding_note(path) or "")
    with pytest.raises(memory.NotUtf8):
        memory.add(path, "Uses WSL", "2026-12-28")
    assert path.read_bytes() == b"\xff\xfe\0\0"


def test_utf16_that_is_cut_off_is_read_as_far_as_it_goes(path: Path) -> None:
    data = b"\xff\xfe" + "- I use npm\r\n- Likes tea".encode("utf-16-le")[:-1]
    path.write_bytes(data)
    assert memory.for_prompt(path) == ("- I use npm\n- Likes te\ufffd", 0)
    assert "is not saved as UTF-8" in (memory.encoding_note(path) or "")
    with pytest.raises(memory.NotUtf8):
        memory.add(path, "Uses WSL", "2026-12-28")
    assert path.read_bytes() == data


def test_a_nul_in_a_fact_does_not_make_the_file_look_like_utf16(tmp_path: Path) -> None:
    path = tmp_path / "memory.md"
    memory.add(path, "\0Uses WSL", "2026-12-28")
    assert memory.for_prompt(path) == ("- Uses WSL (2026-12-28)", 0)
    assert memory.encoding_note(path) is None
