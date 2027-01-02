"""How many tokens a text takes, closely enough to keep a prompt under a server's
limit (#380) and in the model's window (#497).

Characters over agent.CHARS_PER_TOKEN is close for prose and code, but far off for
other text: Qwen's tokenizer gives each digit a token of its own, and a CSV of
numbers comes to 3.5 times that estimate.
"""

from __future__ import annotations

import re
from functools import lru_cache

_CJK = r"\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af"
# One match for about each token of Qwen's tokenizers. A word's space belongs to
# the word, so a single space is no match.
_TOKEN = re.compile(
    # A syllable with a letter that only Vietnamese has, or it counts as three.
    rf"[^\W\d_]{{0,6}}[\u01a0\u01a1\u01af\u01b0\u1ea0-\u1ef9][^\W\d_{_CJK}]{{0,6}}"
    r"|"
    r"[A-Z]?[a-z]{1,12}"  # a word, or a part of a camelCase name
    r"|[A-Z]{1,3}"
    r"|\d"
    r"|\s*\n"  # the end of a line, with the blank lines before it
    r"|[^\S\n]{2,}|\t"  # an indent, or the tab between two columns
    r"|[!-/:-@\[-`{-~]{1,8}"  # ASCII punctuation
    rf"|[{_CJK}]"
    rf"|[^\W\d_a-zA-Z{_CJK}]{{1,3}}"  # letters of other scripts
    r"|[^\x00-\x7f\w\s]"  # symbols and emoji
)
_DIGITS = re.compile(r"\d{1,3}")
_SPACE = re.compile(r"\s+")
_CJK_LETTER = re.compile(f"[{_CJK}]")
# Where a text can stop without changing what it says: after a sentence ("e.g."
# and "Dec. 2025" end none), and before an empty line, a heading or the next
# item of a list. "**only** when I say so" on a line of its own is no item.
_STOP = re.compile(
    r"(?<!\d)[.!?][\"')\]*_`]*(?=\s+[^\sa-z\d])|[\u3002\uff01\uff1f]"
    r"|(?=\n\s*?(?:\n|[-*+\u2022]\s|#{1,6}\s|\d+[.)]\s))"
)


@lru_cache(maxsize=1024)
def text_tokens(text: str, grouped: bool = False) -> int:
    """About how many tokens the text takes. Qwen3.5-4B-NPU's tokenizer counted
    0.99 to 1.14 times as many for 90% of 459 texts: code, logs, tables,
    hashes, prose. Chinese, Japanese, Korean and Vietnamese come to somewhat
    fewer: four of their letters make three tokens here, and often two there.

    grouped: for gpt-oss, which puts up to three digits in one token."""
    if grouped:
        text = _DIGITS.sub("0", text)
    letters = len(_CJK_LETTER.findall(text))
    return len(_TOKEN.findall(text)) - letters // 4


def first_tokens(text: str, count: int) -> str:
    """The start of the text, count tokens of it at most, up to the end of a
    sentence or a list's item: "Delete old logs only when I say so" cut in the
    middle asks for something else. Where that would leave less than half, as
    with a table or code, up to the end of a line, and else of a word."""
    ends = [match.end() for match in _TOKEN.finditer(text)]
    if count >= len(ends):
        return text
    if count <= 0:
        return ""
    end = ends[count - 1]
    stops = [match.end() for match in _STOP.finditer(text) if match.end() <= end]
    for stop in (*stops[-1:], text.rfind("\n", 0, end + 1)):
        if stop > end // 2:
            return text[:stop].rstrip()
    if text[end - 1].isalnum() and text[end].isalnum():
        # Inside a word: back to the one before, unless it is far, as in Chinese.
        space = max(text.rfind(" ", end - 30, end), text.rfind("\n", end - 30, end))
        end = space if space > 0 else end
    return text[:end].rstrip()


def last_tokens(text: str, count: int) -> str:
    """The end of the text, count tokens of it at most, from the start of a word."""
    starts = [match.start() for match in _TOKEN.finditer(text)]
    if count >= len(starts):
        return text
    if count <= 0:
        return ""
    start = starts[-count]
    if text[start - 1].isalnum() and text[start].isalnum():
        # Inside a word: on to the next one, unless there is none nearby, as in
        # Chinese or base64.
        if space := _SPACE.search(text, start, start + 30):
            start = space.end()
    return text[start:]
