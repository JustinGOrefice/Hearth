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
import mmap
import os
import struct
from pathlib import Path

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
        with (
            path.open("rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
        ):
            return _read_template(data)
    except (OSError, ValueError, UnicodeDecodeError, struct.error):
        return None


_U32, _U64 = struct.Struct("<I"), struct.Struct("<Q")


def _read_template(data: mmap.mmap) -> str | None:
    if data[:4] != GGUF_MAGIC or _U32.unpack_from(data, 4)[0] not in (2, 3):
        return None
    keys = _U64.unpack_from(data, 16)[0]  # after the tensors' count
    at = 24
    for _ in range(keys):
        size = _U64.unpack_from(data, at)[0]
        key = data[at + 8 : at + 8 + size]
        kind = _U32.unpack_from(data, at + 8 + size)[0]
        at += 12 + size
        if key == b"tokenizer.chat_template" and kind == _STRING:
            size = _U64.unpack_from(data, at)[0]
            if size > _LONGEST_TEMPLATE or at + 8 + size > len(data):
                return None
            return data[at + 8 : at + 8 + size].decode("utf-8")
        at = _skip(data, at, kind)
    return None


def _skip(data: mmap.mmap, at: int, kind: int) -> int:
    """Where the value of type kind that starts at at ends."""
    if kind == _STRING:
        return at + 8 + int(_U64.unpack_from(data, at)[0])
    if kind == _ARRAY:
        inner, count = _U32.unpack_from(data, at)[0], _U64.unpack_from(data, at + 4)[0]
        at += 12
        if inner in _SIZES:
            return at + _SIZES[inner] * count
        if inner == _STRING:  # the tokenizer's 250,000 tokens: kept quick (#349)
            unpack = _U64.unpack_from
            for _ in range(count):
                at += 8 + unpack(data, at)[0]
            return at
        for _ in range(count):
            at = _skip(data, at, inner)
        return at
    if kind in _SIZES:
        return at + _SIZES[kind]
    raise ValueError(f"unknown GGUF value type {kind}")


def write_copy(template: str, folder: Path) -> Path:
    """Write template to folder under a name from its contents; its full
    path, as llama-server, which runs in another folder, needs it."""
    digest = hashlib.sha256(template.encode("utf-8")).hexdigest()[:16]
    folder = folder.resolve()
    path = folder / f"keep-thinking-{digest}.jinja"
    if not path.exists() or path.read_text(encoding="utf-8") != template:
        folder.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        partial.write_text(template, encoding="utf-8", newline="")
        partial.replace(path)
    return path


def failed_mark(copy: Path) -> Path:
    """The file that says a load with copy failed, and with what: while it is
    there, Hearth loads the model without the copy. Deleting it tries again."""
    return copy.with_suffix(".failed")


def hub_folder(env: dict[str, str] | None = None) -> Path:
    """Where Hugging Face keeps downloaded models, as Lemonade finds them."""
    env = dict(os.environ) if env is None else env
    if cache := env.get("HF_HUB_CACHE"):
        return Path(cache).expanduser()
    if home := env.get("HF_HOME"):
        return Path(home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def checkpoint_file(checkpoint: str, hub: Path) -> Path | None:
    """The GGUF file a Lemonade checkpoint names in Hugging Face's cache, or
    None when it is not there.

    The checkpoint names a file, as ``unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-UD-Q4_K_XL.gguf``
    does, or a variant, as ``unsloth/Qwen3.5-122B-A10B-GGUF:UD-Q4_K_XL`` does:
    the one file whose name holds it, or the first part of a file split in
    parts, which holds the template. A variant more than one file matches
    gives None.
    """
    repo, _, name = checkpoint.partition(":")
    if repo.count("/") != 1 or not name or "/" in name or "\\" in name:
        return None
    folder = hub / ("models--" + repo.replace("/", "--"))
    try:
        revision = (folder / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    snapshot = folder / "snapshots" / revision
    if name.lower().endswith(".gguf"):
        path = snapshot / name
        return path if path.is_file() else None
    variant = name.lower()
    found = [
        p
        for p in snapshot.rglob("*.gguf")
        if variant in p.name.lower() and not p.name.lower().startswith("mmproj")
    ]
    parts = [p for p in found if "-00001-of-" in p.name]
    found = parts or found
    return found[0] if len(found) == 1 and found[0].is_file() else None
