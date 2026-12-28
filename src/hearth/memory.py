"""What Hearth remembers about the user: one fact a line in ~/.hearth/memory.md.

The `remember` tool adds a line, `- fact (2026-12-09)`, and the newest lines
go into every system prompt. The file is the user's to edit, so a line may
have neither the dash nor the date, and blank lines are left where they are.
"""

from __future__ import annotations

import difflib
import os
import re
import shutil
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

from . import reminders
from .config import decode_text, encode_text, text_encoding

# Characters of the file that reach the system prompt.
MEMORY_LIMIT = 3000
OMITTED = "[... older entries omitted]"

# A fact's own text, without the dash before it and the date after it.
_FACT = re.compile(r"^\s*(?:[-*]\s+)?(.*?)(?:\s*\(\d{4}-\d{2}-\d{2}\))?\s*$")
# How alike a fact must be to text that matches none, to be offered for it.
_CLOSE = 0.6

# How alike, word for word, a new fact must be to an old one to say something
# else of the same thing (#219). From the facts Qwen3.5 wrote in #186's runs:
# "Works at Globex" against "Works at Acme" is 0.67. Facts that are only
# like each other are at most 0.6: "Has a cat named Tom" against "Has a dog
# named Rex" is 0.5, "Uses TypeScript for frontend projects" against "Uses
# npm for JavaScript projects" 0.6.
_ALIKE = 0.65
_WORD = re.compile(r"[\w+#]+(?:['.\-][\w+#]+)*")
# Words left out before facts are compared.
_ARTICLES = frozenset({"a", "an", "the"})
_SKIPPED = _ARTICLES | {"user"}
# Words for liking something. A fact that says the same as another but for
# one of them says the same thing: Qwen3.5 saved "User likes dark mode in VS
# Code" beside "User prefers dark mode in VS Code" (#225).
_LIKING = frozenset("like likes prefer prefers love loves enjoy enjoys".split())
# Words that say nothing of what a fact is about, even in common with another
# fact. A fact's other words are its subject: npm, javascript and project in
# "Uses npm for JavaScript projects".
_COMMON = frozenset(
    """
    i me my mine we us our you your he him his she her they them their it its
    this that these those some any every all each both other another
    is am are was were be been being has have had having do does did doing
    will would can could should may might must shall
    not no never don't doesn't didn't isn't longer more anymore now currently
    still also too only just really actually instead usually always often well
    of for in at on to from with without as by about into over under than then
    and or but so if when while
    use used using prefer preferred like liked love loved want wanted need
    needed work worked working live lived living named called
    """.split()
)


class NotUtf8(ValueError):
    """The file was saved in another encoding, so it cannot be rewritten."""

    def __init__(self, path: Path) -> None:
        super().__init__(
            f"{path} is not saved as UTF-8, so Hearth has left it as it is. Open "
            "it in an editor and save it as UTF-8."
        )


class _Saved(NamedTuple):
    """The file as it is saved: in UTF-8, or in UTF-16 with a byte order mark,
    as Windows PowerShell's > writes it (#417)."""

    text: str  # without the mark
    mark: bytes = b""
    encoding: str = "utf-8"  # of the text, going by the mark
    # Whether all of the file is in that encoding. If not, the text has U+FFFD
    # or NULs for what is not, and must not be written back: it would be saved
    # so, losing what the user wrote.
    known: bool = True

    @property
    def wide(self) -> bool:
        """Whether it is in UTF-32, or in UTF-16 without the mark, if only from
        some line on: the text has a NUL beside each letter there."""
        return "\0" in self.text


def _read(path: Path) -> _Saved:
    """The file, with its own line endings; an empty one when there is none."""
    try:
        data = path.read_bytes()
    except OSError:
        return _Saved("")
    mark, encoding = text_encoding(data)
    try:
        text = decode_text(data)
    except UnicodeDecodeError:
        text = decode_text(data, errors="replace")
        return _Saved(text, mark, encoding, known=False)
    # A NUL anywhere counts, not only at the start, where decode_text looks:
    # Windows PowerShell's >> adds lines in UTF-16 to a file in UTF-8. Taking
    # out the fact before them brought the NULs to the start, and remember,
    # refused only then, had lost the old fact and the new one (#417).
    return _Saved(text, mark, encoding, known="\0" not in text)


def encoding_note(path: Path) -> str | None:
    """What to say at startup of a file in an encoding that Hearth does not
    read: the model got it garbled, and nothing told the user (#417)."""
    saved = _read(path)
    if saved.known:
        return None
    if saved.wide:
        so = "the model does not see the facts in it"
    else:
        so = "some letters in it reach the model as \ufffd"
    return (
        f"{path} is not saved as UTF-8, so {so}. Open it in an editor and save "
        "it as UTF-8."
    )


def read_facts(path: Path) -> list[str]:
    """The remembered facts, oldest first: each line of the file that is not blank."""
    saved = _read(path)
    # Without the NULs, forget still finds the fact it is given, and so says
    # that the file is not UTF-8, not that there is no such fact.
    text = saved.text.replace("\0", "") if saved.wide else saved.text
    return [line.strip() for line in text.splitlines() if line.strip()]


def text_of(fact: str) -> str:
    """A fact without its dash and date: `Uses pnpm` for `- Uses pnpm (2026-12-09)`."""
    found = _FACT.match(fact)
    return found[1] if found and found[1] else fact.strip()


def shown(fact: str) -> str:
    """A fact as a list shows it: without the dash, with the date."""
    return re.sub(r"^\s*[-*]\s+", "", fact).strip()


def _plain(text: str) -> str:
    return " ".join(text.split()).casefold()


def find(facts: list[str], text: str) -> list[int]:
    """Which facts contain text, whatever its case and spacing."""
    wanted = _plain(text)
    if not wanted:
        return []
    return [i for i, fact in enumerate(facts) if wanted in _plain(fact)]


def same(facts: list[str], found: list[int]) -> bool:
    """Whether the facts found all say one thing, dates aside.

    One fact does, and so does a fact that was remembered twice: its copies
    cannot be told apart by giving more of the text, so they go together.
    """
    return len({_plain(text_of(facts[i])) for i in found}) == 1


def closest(facts: list[str], text: str) -> list[int]:
    """Up to three facts that text may have meant, the most alike first."""
    wanted = _plain(text_of(text))
    scored = [
        (difflib.SequenceMatcher(None, wanted, _plain(text_of(fact))).ratio(), i)
        for i, fact in enumerate(facts)
    ]
    return [i for score, i in sorted(scored, reverse=True)[:3] if score >= _CLOSE]


def _words(fact: str) -> tuple[list[str], set[str]]:
    """A fact's words, to compare it with others, and the words of its subject.

    In lower case, without a plural's s, so that "Uses" is "use", and without
    "the" or "user": Qwen3.5 writes "User works at Globex".
    """
    words: list[str] = []
    subject: set[str] = set()
    for word in _WORD.findall(text_of(fact).casefold()):
        word = word.removesuffix("'s")
        plural = len(word) > 3 and word.endswith("s") and not word.endswith("ss")
        stem = word[:-1] if plural else word
        if stem in _SKIPPED:
            continue
        words.append(stem)
        if word not in _COMMON and stem not in _COMMON:
            subject.add(stem)
    return words, subject


def alike(
    facts: list[str], fact: str, most: int = 2, apart_from: Iterable[int] = ()
) -> list[int]:
    """Facts that may say something else of what fact is about, the most alike first.

    One is alike when it says the same, word for word, but for a word or two
    ("Works at Globex" and "Works at Acme"), or when fact names its subject:
    two of its words that are not common ("Uses pnpm instead of npm for
    JavaScript projects" and "Uses npm for JavaScript projects"), or its only
    one ("Left Acme last month" and "Works at Acme"). One word in common is
    not enough: "Uses Python for work" is not about "Prefers tabs in Python".
    Copies of one fact count once; facts that say what fact says, as known
    tells, none.
    apart_from: facts that are not looked at.
    """
    words, subject = _words(fact)
    if not words:
        return []
    skip = set(apart_from)
    said = _said(fact)
    matcher = difflib.SequenceMatcher(None, b=words)
    scored = []
    for i, old in enumerate(facts):
        old_words, old_subject = _words(old)
        if i in skip or _same(_said(old), said):
            continue
        matcher.set_seq1(old_words)
        ratio = matcher.ratio()
        shared = len(subject & old_subject)
        named = min(2, len(old_subject))
        if ratio >= _ALIKE or (named and shared >= named):
            scored.append((-ratio, -shared, i))
    found: list[int] = []
    for _, _, i in sorted(scored):
        copy = any(_same(_said(facts[i]), _said(facts[j])) for j in found)
        if not copy and len(found) < most:
            found.append(i)
    return found


def _said(fact: str) -> tuple[str, ...]:
    """What a fact says, to tell whether another says the same.

    Its words in lower case, without punctuation, a "'s", "a", "an" or "the",
    or "User" in front: Qwen3.5 saved "User switched from VS Code to Neovim as
    their primary editor" beside "Switched from VS Code to Neovim as their
    primary editor" (#225). A plural's s still counts: "Has cats" says more
    than "Has a cat". Elsewhere "user" counts too: "Works in user research" is
    not "Works in research". A fact with no words is its plain text.
    """
    words = [
        word.removesuffix("'s") for word in _WORD.findall(text_of(fact).casefold())
    ]
    words = [word for word in words if word not in _ARTICLES]
    if words[:1] == ["user"]:
        words = words[1:]
    return tuple(words) or (_plain(text_of(fact)),)


def _same(said: tuple[str, ...], other: tuple[str, ...]) -> bool:
    """Whether two facts, as _said gives them, say the same thing.

    They do when their words are the same, or are but for one word for liking
    something ("prefers" and "likes"), in the same place. One word that is
    not one of those is enough to differ: "Prefers tabs in Go" is not
    "Prefers tabs in Python".
    """
    if said == other:
        return True
    if len(said) != len(other):
        return False
    differ = [{one, two} for one, two in zip(said, other, strict=True) if one != two]
    return len(differ) == 1 and differ[0] <= _LIKING


def known(facts: list[str], fact: str) -> list[int]:
    """Which facts already say this, dates aside.

    In other case, spacing or punctuation, with or without "a", "an" or
    "the", or "User" in front, or with one word for liking something for
    another ("likes" for "prefers"), a fact says the same: see _said and
    _same.
    """
    said = _said(fact)
    return [i for i, old in enumerate(facts) if _same(_said(old), said)]


def add(path: Path, fact: str, date: str, instead_of: Sequence[int] = ()) -> list[str]:
    """Append a fact as its own line, after whatever the file holds.

    It is written in the file's own encoding. Raises NotUtf8 when that is not
    known, rather than leave a file in two encodings (#417). A fact in ASCII
    still goes into a file in a code page, where its bytes are the same.

    instead_of: facts to take out, as remove does, and returned. Both are done
    in one write: with two, a second one that failed left neither fact (#432).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = _read(path)
    rest = saved.text
    removed: list[str] = []
    if instead_of:
        rest, removed = _without(path, saved, instead_of)
    ascii_fits = saved.encoding == "utf-8" and not saved.wide
    if not saved.known and not (ascii_fits and fact.isascii()):
        raise NotUtf8(path)
    # A file edited by hand may end without a line break.
    start = "\n" if rest and not rest.endswith(("\n", "\r")) else ""
    # Without a NUL, which would make the file look like UTF-16 (_read), and
    # with U+FFFD for half an emoji (#395).
    line = encode_text(f"{start}- {fact} ({date})\n".replace("\0", "")).decode()
    if removed:
        _rewrite(path, saved, rest + line)
    else:
        with path.open("ab") as handle:
            handle.write(line.encode(saved.encoding))
    return removed


def remove(path: Path, numbers: Sequence[int]) -> list[str]:
    """Take facts out of the file by their place in read_facts; return them.

    Every other line stays as it is, blank lines and line endings too, and so
    does the file's encoding, with its byte order mark.
    Raises NotUtf8 for a file that cannot be read back as it was written.
    """
    saved = _read(path)
    rest, removed = _without(path, saved, numbers)
    _rewrite(path, saved, rest)
    return removed


def _without(
    path: Path, saved: _Saved, numbers: Sequence[int]
) -> tuple[str, list[str]]:
    """The file's text without those facts, and the facts."""
    if not saved.known:
        raise NotUtf8(path)
    lines = saved.text.splitlines(keepends=True)
    places = [i for i, line in enumerate(lines) if line.strip()]
    gone = {places[n] for n in numbers}
    rest = "".join(line for i, line in enumerate(lines) if i not in gone)
    return rest, [lines[i].strip() for i in sorted(gone)]


def _rewrite(path: Path, saved: _Saved, text: str) -> None:
    """Give the file this text, all of it or, when a write fails, none (#432)."""
    path = path.resolve()  # a link stays one
    # Renaming needs no leave to write the file itself: one that the user made
    # read-only is refused here, as before.
    reminders.once_free(lambda: path.open("r+b").close())
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(saved.mark + text.encode(saved.encoding))
            out.flush()
            # On the disk before it takes the old one's place, or a power cut
            # could leave an empty file.
            os.fsync(out.fileno())
        shutil.copymode(path, temporary)
        reminders.once_free(lambda: os.replace(temporary, path))
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def for_prompt(path: Path, limit: int = MEMORY_LIMIT) -> tuple[str, int]:
    """The facts for the system prompt, and how many older ones were left out.

    A file within the limit goes in whole. Past it, the newest facts that fit
    go in, each of them whole: cutting at a character count left the first
    line of the prompt's list as the tail end of a fact.

    Nothing goes in of a file with NULs in it, which the user is told of at
    startup (encoding_note).
    """
    saved = _read(path)
    if saved.wide:
        return "", 0
    text = saved.text.replace("\r\n", "\n").strip()
    if len(text) <= limit:
        return text, 0
    facts = [line.strip() for line in saved.text.splitlines() if line.strip()]
    kept: list[str] = []
    size = 0
    for fact in reversed(facts):
        if size + len(fact) + 1 > limit:
            break
        kept.append(fact)
        size += len(fact) + 1
    if not kept:  # one fact longer than the limit: its end, as before
        kept = [facts[-1][-limit:].lstrip()]
    return "\n".join([OMITTED, *reversed(kept)]), len(facts) - len(kept)
