"""text_tokens, which keeps a prompt under a server's limit (#380)."""

from __future__ import annotations

import pytest

from hearth.agent import CHARS_PER_TOKEN
from hearth.tokens import last_tokens, text_tokens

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


def test_last_tokens_is_the_end_of_the_text() -> None:
    text = "one two three, four"
    assert last_tokens(text, 2) == ", four"
    assert last_tokens(text, 3) == "three, four"
    assert last_tokens(text, 5) == last_tokens(text, 99) == text
    assert last_tokens(text, 0) == ""
    # A word is not cut in two, where there are words.
    assert last_tokens("word12 word34 word56", 5) == "word56"
    assert last_tokens("123456789", 4) == "6789"
