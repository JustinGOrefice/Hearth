"""How many tokens a text takes, closely enough to keep a prompt under a server's
limit (#380).

Characters over agent.CHARS_PER_TOKEN is enough for a window with room to spare,
but it is far off for text that is not prose: Qwen's tokenizer gives each digit a
token of its own, and a CSV of numbers comes to 3.5 times that estimate.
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
_SPACE = re.compile(r"\s+")
_CJK_LETTER = re.compile(f"[{_CJK}]")


@lru_cache(maxsize=1024)
def text_tokens(text: str) -> int:
    """About how many tokens the text takes. Qwen3.5-4B-NPU's tokenizer counted
    0.99 to 1.14 times as many for 90% of 459 texts: code, logs, tables,
    hashes, prose. Chinese, Japanese, Korean and Vietnamese come to somewhat
    fewer: four of their letters make three tokens here, and often two there."""
    letters = len(_CJK_LETTER.findall(text))
    return len(_TOKEN.findall(text)) - letters // 4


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
