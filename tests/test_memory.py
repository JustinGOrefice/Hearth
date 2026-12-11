"""Tests for the file of remembered facts."""

from pathlib import Path

import pytest

from hearth import memory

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
    assert memory.alike(facts, "?!") == []
    assert memory.alike([], "Works at Globex") == []


def test_known_finds_a_fact_whatever_its_date() -> None:
    assert memory.known(FACTS, "i use  NPM") == [1]
    assert memory.known(FACTS, "I use npm (2026-12-09)") == [1]
    assert memory.known(FACTS, "I use npm scripts") == []


def test_add_and_remove_leave_the_other_lines_as_they_are(path: Path) -> None:
    by_hand = b"About me\r\n\r\n- Name is Sam\r\n- I use npm\r\nlast line"
    path.write_bytes(by_hand)

    memory.add(path, "Uses WSL", "2026-12-09")
    assert path.read_bytes() == by_hand + b"\n- Uses WSL (2026-12-09)\n"

    # Facts are numbered without the blank lines, from 0.
    assert memory.remove(path, [2, 0]) == ["About me", "- I use npm"]
    assert path.read_bytes() == (
        b"\r\n- Name is Sam\r\nlast line\n- Uses WSL (2026-12-09)\n"
    )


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
    assert memory.remove(path, [0, 1, 2]) == FACTS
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
