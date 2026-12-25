"""Hearth's copy of a GGUF model's chat template, for llama.cpp's prompt cache.

Qwen3.5's chat template writes an empty thinking block, ``<think>\\n\\n</think>``,
before each reply after the last user message, and none before the replies
above it. So each new user message, a follow-up or a nudge, rewrites every
earlier reply of the turn, and llama.cpp reads all of it again: 3,679 tokens
(25 s) for a one-sentence follow-up after a 13-step turn of Qwen3.5-9B-GGUF
(#349). Hearth's copy changes one line, so that a reply without thinking keeps
its empty block wherever it is. Hearth never sends thinking back, so for
Hearth's messages that is the only change.

The copy is made from the template stored in the model's own GGUF file, so it
follows the file; a template without that line is left alone.
"""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path
from typing import BinaryIO

# The line of Qwen3.5's template that writes the thinking block only after the
# last user message, and Hearth's line in its place.
STOCK_LINE = "{%- if loop.index0 > ns.last_query_index %}"
KEPT_LINE = "{%- if loop.index0 > ns.last_query_index or not reasoning_content %}"
# What the branch it opens writes: the reply with its thinking block.
THINKING_BLOCK = "'\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content"

GGUF_MAGIC = b"GGUF"
# Sizes of GGUF's fixed-size value types, by type number.
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_STRING, _ARRAY = 8, 9
# No chat template is this long; a bigger number means a damaged file.
_LONGEST_TEMPLATE = 1 << 20


def keep_empty_thinking(template: str) -> str | None:
    """template with the empty thinking block kept before every reply, or None
    when it is not Qwen3.5's template as Hearth knows it."""
    if template.count(STOCK_LINE) != 1:
        return None
    head, tail = template.split(STOCK_LINE)
    branch = tail.split("{%- else %}", 1)[0]
    if THINKING_BLOCK not in branch:
        return None
    return head + KEPT_LINE + tail


def gguf_chat_template(path: Path) -> str | None:
    """The chat template stored in a GGUF file, or None if it has none or the
    file is not one Hearth can read. Only the header is read."""
    try:
        with path.open("rb") as f:
            return _read_template(f)
    except (OSError, EOFError, ValueError, UnicodeDecodeError, struct.error):
        return None


def _read_template(f: BinaryIO) -> str | None:
    def read(n: int) -> bytes:
        data = f.read(n)
        if len(data) != n:
            raise EOFError
        return data

    def number(fmt: str) -> int:
        value: int = struct.unpack(fmt, read(struct.calcsize(fmt)))[0]
        return value

    def skip(kind: int) -> None:
        if kind == _STRING:
            f.seek(number("<Q"), os.SEEK_CUR)
        elif kind == _ARRAY:
            inner, count = number("<I"), number("<Q")
            if inner in _SIZES:
                f.seek(_SIZES[inner] * count, os.SEEK_CUR)
            else:
                for _ in range(count):
                    skip(inner)
        elif kind in _SIZES:
            f.seek(_SIZES[kind], os.SEEK_CUR)
        else:
            raise ValueError(f"unknown GGUF value type {kind}")

    if read(4) != GGUF_MAGIC or number("<I") not in (2, 3):
        return None
    number("<Q")  # tensors
    for _ in range(number("<Q")):
        key = read(number("<Q"))
        kind = number("<I")
        if key == b"tokenizer.chat_template" and kind == _STRING:
            size = number("<Q")
            if size > _LONGEST_TEMPLATE:
                return None
            return read(size).decode("utf-8")
        skip(kind)
    return None


def write_copy(template: str, folder: Path) -> Path:
    """Write template to folder under a name from its contents; its path."""
    digest = hashlib.sha256(template.encode("utf-8")).hexdigest()[:16]
    path = folder / f"keep-thinking-{digest}.jinja"
    if not path.exists() or path.read_text(encoding="utf-8") != template:
        folder.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        partial.write_text(template, encoding="utf-8", newline="")
        partial.replace(path)
    return path


def hub_folder(env: dict[str, str] | None = None) -> Path:
    """Where Hugging Face keeps downloaded models, as Lemonade finds them."""
    env = dict(os.environ) if env is None else env
    if cache := env.get("HF_HUB_CACHE"):
        return Path(cache).expanduser()
    if home := env.get("HF_HOME"):
        return Path(home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def checkpoint_file(checkpoint: str, hub: Path) -> Path | None:
    """The GGUF file a Lemonade checkpoint names, such as
    ``unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-UD-Q4_K_XL.gguf``, in Hugging Face's
    cache, or None when it is not there or the name is not a file's."""
    repo, _, name = checkpoint.partition(":")
    if repo.count("/") != 1 or not name.lower().endswith(".gguf") or "/" in name:
        return None
    folder = hub / ("models--" + repo.replace("/", "--"))
    try:
        revision = (folder / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    path = folder / "snapshots" / revision / name
    return path if path.is_file() else None
