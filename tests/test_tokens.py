"""text_tokens, which keeps a prompt under a server's limit (#380)."""

from __future__ import annotations

import pytest

from hearth.agent import CHARS_PER_TOKEN
from hearth.tokens import first_tokens, last_tokens, text_tokens

# With the counts of Qwen3.5-4B-NPU's own tokenizer.
COUNTED = {
    "prose": (
        "My flight is on Friday at nine, so please remind me to pack my passport "
        "and the charger the evening before.",
        23,
    ),
    "numbers": (
        "2026-03-14,512.40,498.7731,1204466\n2026-03-15,498.77,503.1200,998210\n",
        69,
    ),
    "code": (
        "def restock(self, stock: int) -> bool:\n"
        '    """True when stock is low."""\n'
        "    return stock <= self.PERISHABLE_RESTOCK_AT\n",
        38,
    ),
    "hash": (
        "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        64,
    ),
    "json": (
        '{"type": "function", "function": {"name": "read_file", "parameters": '
        '{"path": {"type": "string"}}}}',
        30,
    ),
    "log": (
        '192.168.4.17 - - [26/Dec/2026:19:12:46 +0000] "GET /api/v1/items/4411 '
        'HTTP/1.1" 200 5120',
        68,
    ),
    # As a table's columns come out of a spreadsheet (read_document).
    "columns": (
        "17\tAna\t42.50\t2026-12-18\tyes\n18\tOmar\t7.25\t2026-12-19\tno\n",
        48,
    ),
}


@pytest.mark.parametrize("kind", COUNTED)
def test_text_tokens_is_close_to_the_tokenizers_count(kind: str) -> None:
    text, count = COUNTED[kind]
    assert text_tokens(text) == pytest.approx(count, rel=0.05)


@pytest.mark.parametrize(
    ("kind", "count"), [("numbers", 39), ("hash", 46), ("log", 47), ("columns", 33)]
)
def test_grouped_is_close_to_gpt_osss_tokenizers_count(kind: str, count: int) -> None:
    text, _ = COUNTED[kind]
    assert text_tokens(text, grouped=True) == pytest.approx(count, rel=0.05)


def test_the_length_alone_is_far_off_for_numbers() -> None:
    text, count = COUNTED["numbers"]
    assert count > 3 * len(text) / CHARS_PER_TOKEN


def test_text_tokens_of_other_scripts_is_not_too_low() -> None:
    # The tokenizer's counts.
    for text, count in (
        ("今天天气很好，我们下午去公园散步。", 10),
        ("Сегодня хорошая погода, и мы идём гулять.", 13),
        ("Heute ist das Wetter schön, also los.", 10),
    ):
        assert text_tokens(text) >= count * 0.9
    assert text_tokens("") == 0


def test_text_tokens_of_other_scripts_is_not_far_too_high() -> None:
    # Counted at up to twice what they take, chats in these languages lost
    # their first message with 1,000 tokens to spare (#380).
    for text, count in (
        ("今天天气很好，我们下午去公园散步。", 10),
        ("오늘은 날씨가 좋아서 공원을 산책했습니다.", 12),
        ("Hãy dời cuộc họp sang mười giờ sáng thứ tư.", 11),
    ):
        assert count * 0.9 <= text_tokens(text) <= count * 1.45


def test_first_tokens_stops_where_the_text_still_says_the_same() -> None:
    rule = "Use metric units. Delete old logs only when I say so. Then tell me."
    size = text_tokens(rule)
    assert first_tokens(rule, size) == first_tokens(rule, 99) == rule
    # Not "Delete old logs", which asks for something else.
    for count in range(4, 8):
        assert first_tokens(rule, count) == "Use metric units."
    assert first_tokens(rule, size - 1).endswith("when I say so.")
    assert first_tokens(rule, 0) == ""
    # An item of a list, a paragraph and a heading end without a full stop.
    for rest in ("- keep logs\n- ask first", "\nAsk before you", "## Ask before you"):
        assert first_tokens(f"- metric units\n{rest}", 6) == "- metric units"
    assert first_tokens("1. metric units\n2. ask before you", 9) == "1. metric units"


@pytest.mark.parametrize(
    "start",
    [
        'Say "yes." Ask',
        "(Keep the logs.) Ask",
        "**Keep the logs.** Ask",
        "\u4fdd\u7559\u65e5\u5fd7\u3002\u5148\u95ee",
        "- keep the logs\n  - ask",
        "1) keep the logs\n2) ask",
        "\u2022 keep the logs\n\u2022 ask",
        "keep the logs  \n\nask",
    ],
)
def test_first_tokens_knows_where_a_sentence_or_an_item_ends(start: str) -> None:
    kept = first_tokens(start + " me first", text_tokens(start))
    assert kept and start.startswith(kept)
    assert not start.removeprefix(kept).lstrip()[:1].isspace()
    rest = start.removeprefix(kept).strip(" \n-)12\u2022")
    assert rest.lower() in ("ask", "\u5148\u95ee")


def test_first_tokens_does_not_take_a_rule_for_its_opposite() -> None:
    # A wrapped line may begin like an item, and "e.g." ends no sentence.
    for rule in (
        "Delete logs\n**only** when I say so",
        "Push\n*never* without asking",
        "Delete logs, e.g. those in tmp, only when I say so",
        "Delete logs older than Dec. 2025 only when I say so",
        "Delete logs\n--dry-run until I say so",
        "Close issue\n#12 only when I say so",
    ):
        before = "Keep answers short, and use metric units in all of them."
        text = f"{before} {rule}. Then tell me."
        for count in range(text_tokens(before), text_tokens(f"{before} {rule}")):
            assert first_tokens(text, count) == before


def test_first_tokens_keeps_half_at_least() -> None:
    # A table, code or plain lines have no sentence's end: a file with one
    # after its heading was cut down to the heading.
    for line in ("| a | b |", "make build", "indent: four spaces"):
        text = "# Rules\n\nRead this.\n" + "\n".join([line] * 50)
        kept = first_tokens(text, 100)
        assert text_tokens(kept) > 50 and kept.endswith(f"\n{line}")
    words = "# Rules\n" + "word " * 200
    assert first_tokens(words, 100).endswith("word word")
    assert text_tokens(first_tokens(words, 100)) == 100


def test_first_tokens_stops_at_a_word_where_nothing_ends() -> None:
    assert first_tokens("one two three four", 2) == "one two"
    assert first_tokens("one word12 word34", 3) == "one"
    assert first_tokens("123456789", 4) == "1234"
    assert first_tokens("\u4e00" * 9, 4) == "\u4e00" * 4


def test_last_tokens_is_the_end_of_the_text() -> None:
    text = "one two three, four"
    assert last_tokens(text, 2) == ", four"
    assert last_tokens(text, 3) == "three, four"
    assert last_tokens(text, 5) == last_tokens(text, 99) == text
    assert last_tokens(text, 0) == ""
    # A word is not cut in two, where there are words.
    assert last_tokens("word12 word34 word56", 5) == "word56"
    assert last_tokens("123456789", 4) == "6789"
