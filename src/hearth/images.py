"""Images attached to a message, for models that read them (#169).

An image goes with the user's message it was attached to, under the key
"attached": its path, name, type, size in pixels, what it costs in tokens,
and its bytes as base64 ("data"). The message's text stays a string, as
everywhere else in Hearth. Only the request turns the images into
`image_url` parts, which the Ollama client turns into Ollama's own form.

An image an editor sends to `hearth serve`'s agent comes as a `data:` URL,
and has a name such as "image 1" but no path.

An image is dropped as old tool output is: its data goes, and the model
sees `[image: name]` in its place. A saved conversation keeps the path and
not the data, so a resumed one shows the name too.

No library reads the images: their size comes from the file's header, and
Ollama scales a large one down for the model itself.

A model in READ_APART reads each image in a request of its own before the
turn. The image then has what it read under "read", and the model sees that
reading in the image's note. Its data moves from "data" to "kept", where
nothing sends or counts it, for the view_image tool to look at again (#306).
"""

from __future__ import annotations

import base64
import contextlib
import math
import os
import re
import struct
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

from .computers import other_computer

# A sanity limit, not the model's. Ollama took a 36 MB PNG at 4000 by 3000
# pixels; a phone's photo is 3 to 12 MB.
MAX_IMAGE_BYTES = 20 * 1024 * 1024

# What an image costs on Ollama's Qwen3.5 models, measured on bonsai-2:27b
# and ornith-1.5:9b (#169): one token per 32 by 32 pixels, and 2 more. One
# of 3840 by 2160 or larger cost about 4,100, as Ollama scales it down; a
# tiny one cost 11. An image whose size cannot be read counts as the most.
_PATCH = 32
MOST_IMAGE_TOKENS = 4100
_FEWEST_IMAGE_TOKENS = 11

# Models that read images in a request of their own. Qwen3.5-4B-NPU reads
# them, but its server refuses a prompt that holds one past 4,096 tokens, and
# Hearth's own prompt is about 2,400: a 1920 by 1080 screenshot would not fit
# (#169). Alone with a short prompt, any image fits, as the server scales a
# large one to about 2,000 tokens. The conversation keeps what it read.
READ_APART = ("Qwen3.5-4B-NPU",)
# Plain words: told it was the eyes of an assistant that cannot see, the
# model spent a thousand tokens on whether it could see the picture.
READ_APART_PROMPT = (
    "The user sent this picture with the message below. Say what the picture "
    "shows that bears on the message, and copy any text in it exactly, line "
    "by line."
)
# For an image sent with no message, as an editor can send one.
READ_ALONE_PROMPT = (
    "The user sent this picture with no message. Say what the picture shows, "
    "and copy any text in it exactly, line by line."
)
# The most of the user's message that goes with the image: a long one
# would not leave the image room. Its start and its end, as an editor puts
# the question after the files attached to it.
READ_APART_CHARS = 2000

# Why a reading ended before it was done, under the image's "cut_off", which
# is True where the token limit ended it.
LOOPED = "looped"

KEY = "attached"
# Where an image that was read apart has its data. The most a conversation
# keeps there, in characters of base64, is about two of the largest images,
# or dozens of screenshots.
KEPT = "kept"
MOST_KEPT = 50 * 1024 * 1024
SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")
KINDS = "PNG, JPEG, GIF, WebP or BMP"

# A word of a message that may be a path: quoted, or a run without spaces
# where a backslash may keep a space in it (`my\ photo.png`, as a terminal
# writes a dropped file's path).
_WORD = re.compile(r"'([^']+)'|\"([^\"]+)\"|((?:\\ |\S)+)")
_WINDOWS_PATH = re.compile(r"^([A-Za-z]):[\\/](.*)$")
# An image asked for by its place in the conversation: "2", "#2", "image 2".
_PLACE = re.compile(r"(?:image\s*)?#?(\d+)")


class ImageError(ValueError):
    """An image that cannot be attached; the text says why, to the user."""


class ModelServer(Protocol):
    """A model server's client, as asked for its models here. llm.py has the
    clients and imports this module, so their own class is not named."""

    def list_models(self) -> list[dict[str, Any]]:
        """The downloaded models, each with an id and perhaps labels."""


def image_type(head: bytes) -> str | None:
    """The image's MIME type, from its first bytes; None if not one of ours."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[:2] == b"BM" and len(head) >= 26:
        return "image/bmp"
    return None


def dimensions(data: bytes, kind: str) -> tuple[int, int] | None:
    """Width and height from the image's header; None if they cannot be read."""
    try:
        if kind == "image/png":
            width, height = struct.unpack(">II", data[16:24])
        elif kind == "image/gif":
            width, height = struct.unpack("<HH", data[6:10])
        elif kind == "image/bmp":
            width, height = struct.unpack("<ii", data[18:26])
            height = abs(height)  # negative: stored top row first
        elif kind == "image/webp":
            found = _webp_size(data)
            if found is None:
                return None
            width, height = found
        elif kind == "image/jpeg":
            found = _jpeg_size(data)
            if found is None:
                return None
            width, height = found
        else:
            return None
    except (struct.error, ValueError):  # a file cut short
        return None
    return (width, height) if width > 0 and height > 0 else None


def _webp_size(data: bytes) -> tuple[int, int] | None:
    chunk = data[12:16]
    if chunk == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
        width, height = struct.unpack("<HH", data[26:30])
        return width & 0x3FFF, height & 0x3FFF
    if chunk == b"VP8L" and data[20:21] == b"\x2f" and len(data) >= 25:
        b0, b1, b2, b3 = data[21:25]
        return 1 + (((b1 & 0x3F) << 8) | b0), 1 + (
            ((b3 & 0x0F) << 10) | (b2 << 2) | ((b1 & 0xC0) >> 6)
        )
    if chunk == b"VP8X" and len(data) >= 30:
        return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(
            data[27:30], "little"
        )
    return None


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    """The size in the first start-of-frame segment, found by walking the
    segments from the start of the file."""
    at = 2
    while at + 4 <= len(data):
        if data[at] != 0xFF:
            return None
        marker = data[at + 1]
        if marker == 0xFF:  # padding before a marker
            at += 1
            continue
        if 0xD0 <= marker <= 0xD9 or marker == 0x01:  # no length follows
            at += 2
            continue
        (length,) = struct.unpack(">H", data[at + 2 : at + 4])
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height, width = struct.unpack(">HH", data[at + 5 : at + 9])
            return width, height
        at += 2 + length
    return None


def image_tokens(size: tuple[int, int] | None) -> int:
    """About what the image costs the model, in tokens."""
    if size is None:
        return MOST_IMAGE_TOKENS
    width, height = size
    patches = math.ceil(width / _PATCH) * math.ceil(height / _PATCH)
    return max(_FEWEST_IMAGE_TOKENS, min(patches + 2, MOST_IMAGE_TOKENS))


def read_image(path: Path) -> dict[str, Any]:
    """The image at path, to attach to a message. ImageError says why not."""
    name = path.name
    try:
        size = path.stat().st_size
    except OSError:
        raise ImageError(f"There is no file at {path}.") from None
    if not path.is_file():
        raise ImageError(f"{path} is not a file.")
    if size > MAX_IMAGE_BYTES:
        raise _too_big(name, size)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ImageError(f"Could not read {name}: {exc.strerror or exc}") from None
    image = _attached(name, data)
    # One form for a file however it was named, `../a.png` or through a link,
    # so it is attached once. A path that will not resolve is kept as named.
    with contextlib.suppress(OSError, RuntimeError):
        path = path.resolve()
    return {"path": str(path), **image}


def from_data_url(url: str, name: str) -> dict[str, Any]:
    """An image sent as a `data:` URL, as an editor sends one to `hearth
    serve`, to attach to a message. It has the name given, and no path.
    ImageError says why not: an address such as https:// is not fetched."""
    head, comma, data = url.partition(",")
    if head[:5].lower() != "data:" or not comma:
        raise ImageError(
            f"{name} is not a data: URL. Hearth takes an image only with its "
            "bytes in the request, and fetches none from an address."
        )
    if not head.lower().endswith(";base64"):
        raise ImageError(f"{name} is a data: URL without base64, which Hearth needs.")
    try:
        raw = base64.b64decode("".join(data.split()), validate=True)
    except ValueError:  # binascii.Error
        raise ImageError(f"{name} is not valid base64.") from None
    if len(raw) > MAX_IMAGE_BYTES:
        raise _too_big(name, len(raw))
    return _attached(name, raw)


def _too_big(name: str, size: int) -> ImageError:
    return ImageError(
        f"{name} is {size / 1024 / 1024:.1f} MB, and an image can be at most "
        f"{MAX_IMAGE_BYTES // 1024 // 1024} MB. Make it smaller, or save it "
        "as a JPEG, and attach it again."
    )


def _attached(name: str, data: bytes) -> dict[str, Any]:
    """The image in data as a message carries it, but for its path."""
    kind = image_type(data[:32])
    if kind is None:
        raise ImageError(f"{name} is not an image Hearth can attach ({KINDS}).")
    pixels = dimensions(data, kind)
    return {
        "name": name,
        "type": kind,
        "width": pixels[0] if pixels else None,
        "height": pixels[1] if pixels else None,
        "tokens": image_tokens(pixels),
        "data": base64.b64encode(data).decode("ascii"),
    }


def _same_model(listed: Any, model: str) -> bool:
    return listed in (model, f"{model}:latest") or f"{listed}:latest" == model


# The model recipe on Lemonade whose server cannot load a WebP image: it
# answers "Failed to load image or audio file" (#169).
NO_WEBP_RECIPE = "llamacpp"


def _reads(entry: dict[str, Any]) -> bool | None:
    # Lemonade labels none of its NPU models `vision`. Qwen3.5-4B-NPU read a
    # test picture's text in each kind Hearth attaches, and the error in a
    # screenshot, on its own (#169).
    if entry.get("id") in READ_APART:
        return True
    labels = [str(label).lower() for label in entry.get("labels") or []]
    return "vision" in labels if labels else None


def _entry(client: ModelServer, model: str) -> dict[str, Any] | None:
    """The model's entry in the server's list of models; None if not there."""
    try:
        models = client.list_models()
    except Exception:  # noqa: BLE001 - any failure just means "unknown"
        return None
    return next((m for m in models if _same_model(m.get("id"), model)), None)


def reads_images(client: ModelServer, model: str) -> bool | None:
    """Whether the model reads images, as the server's list of models says:
    Ollama's capabilities, Lemonade's labels. None where it does not say."""
    entry = _entry(client, model)
    return _reads(entry) if entry else None


def image_readers(client: ModelServer) -> list[str]:
    """The downloaded models that read images."""
    try:
        models = client.list_models()
    except Exception:  # noqa: BLE001
        return []
    return [str(m.get("id")) for m in models if _reads(m)]


def refuse_webp(
    image: dict[str, Any], model: str, entry: dict[str, Any] | None
) -> None:
    """ImageError for a WebP image where the model's server cannot load one.
    entry: the model's in the server's list, or None where that is not known,
    and then the image is taken."""
    if image["type"] != "image/webp" or not entry:
        return
    if entry.get("recipe") == NO_WEBP_RECIPE:
        raise ImageError(
            f"{model} runs on llama.cpp, which cannot read WebP images, so "
            f"{image['name']} was not attached. Save it as a PNG or JPEG, and "
            "attach that."
        )


def over_half(images: list[dict[str, Any]], budget: int) -> str | None:
    """What the images of one message cost, in words, where that is more than
    half of the budget (Agent.image_budget), the most they may take. The latest
    message's images are never dropped to fit, so the rest needs its room."""
    total = sum(image["tokens"] for image in images)
    if total <= budget // 2:
        return None
    return (
        f"about {total:,} tokens, more than half of the {budget:,} that go to the model"
    )


def describe(image: dict[str, Any]) -> str:
    """The image's name, size and cost, for a line to the user."""
    size = (
        f"{image['width']}×{image['height']}, "
        if image.get("width") and image.get("height")
        else ""
    )
    return f"{image['name']} ({size}about {image['tokens']:,} tokens)"


def image_paths(text: str, cwd: Path, wsl: bool = False) -> list[Path]:
    """The image files a message names: dragged into the prompt, or typed.

    A path may be quoted, have its spaces kept by backslashes, be a file://
    address, start with ~, or be relative to cwd. On WSL, a Windows path
    such as `C:\\Users\\me\\a.png` is the same file under /mnt/c.
    """
    found: list[Path] = []
    for match in _WORD.finditer(text):
        word = next(group for group in match.groups() if group is not None)
        if not word.lower().rstrip(".,;:!?)").endswith(SUFFIXES):
            continue
        path = _a_file(word, cwd, wsl) or _a_file(word.rstrip(".,;:!?)"), cwd, wsl)
        if path is not None and path not in found:
            found.append(path)
    return found


def split_path(text: str) -> tuple[str, str]:
    """A path at the start of text, quoted or not, and the rest of the text."""
    text = text.strip()
    match = _WORD.match(text)
    if match is None:
        return "", ""
    word = next(group for group in match.groups() if group is not None)
    return word, text[match.end() :].strip()


def starts_with_a_file(text: str, cwd: Path, wsl: bool = False) -> bool:
    """Whether text begins with a file's path, as a file dropped on the prompt does.

    Terminals drop an absolute path unquoted, so a message can begin with a
    slash. A command's name has no slash after its first, so `/help` stays a
    command even where a file of that name sits at the root, as /init does on
    WSL.
    """
    word, _ = split_path(text)
    return "/" in word[1:] and (
        _elsewhere(word, cwd) or _a_file(word, cwd, wsl) is not None
    )


def as_path(word: str, cwd: Path, wsl: bool = False) -> Path:
    """The path a word names, as image_paths reads it."""
    if word.startswith("file://"):
        # On Windows, file:///C:/a.png is C:\a.png, without the first slash, and
        # file://nas/share/a.png is \\nas\share\a.png.
        host, path = urlsplit(word)[1:3]
        there = os.name == "nt" and re.fullmatch(r"(?!localhost$)[^:]+", host)
        word = f"//{host}{unquote(path)}" if there else url2pathname(path)
    elif wsl and (windows := _WINDOWS_PATH.match(word)):
        drive, rest = windows.groups()
        word = f"/mnt/{drive.lower()}/" + rest.replace("\\", "/")
    else:
        word = word.replace("\\ ", " ")
    named = Path(word).expanduser()
    return named if named.is_absolute() else cwd / named


def images_elsewhere(text: str, cwd: Path) -> list[str]:
    """The images on another computer that a message names, as it names them.
    image_paths leaves them out: only to ask whether one is there makes Windows
    connect to that computer, and text that was pasted can name any."""
    words = (next(filter(None, match.groups())) for match in _WORD.finditer(text))
    names = (word.rstrip(".,;:!?)") for word in words)
    return [
        name
        for name in dict.fromkeys(names)
        if name.lower().endswith(SUFFIXES) and _elsewhere(name, cwd)
    ]


def _elsewhere(word: str, cwd: Path) -> bool:
    try:  # not joined to cwd, so that it is seen where a `..` leads
        return other_computer(str(as_path(word, Path())), cwd) is not None
    except (OSError, RuntimeError, ValueError):
        return False


def _a_file(word: str, cwd: Path, wsl: bool) -> Path | None:
    if _elsewhere(word, cwd):
        return None
    try:
        path = as_path(word, cwd, wsl)
        return path.resolve() if path.is_file() else None
    except (OSError, RuntimeError, ValueError):
        return None


def name_note(image: dict[str, Any]) -> str:
    """What stands for an image not sent: its name, and what the model read
    in it where it read the image on its own."""
    name = image.get("name", "image")
    if "read" not in image:
        return f"[image: {name}]"
    saw = what_it_saw(image)
    return f"[image: {name}. You read it on its own first, and saw:\n{saw}\n]"


def what_it_saw(image: dict[str, Any]) -> str:
    """What the model read in an image, with why it stopped if it was cut off,
    or why there is nothing."""
    read, cut_off = image["read"], image.get("cut_off")
    if read and cut_off:
        why = (
            "as it began to repeat itself"
            if cut_off == LOOPED
            else "at the token limit"
        )
        return f"{read}\n(The reading stopped there, {why}.)"
    if cut_off == LOOPED:
        return "(nothing: you began to repeat yourself before the reading began)"
    if cut_off:
        return "(nothing: the reading stopped at the token limit before it began)"
    return read or "(nothing: the reading came back empty)"


def apart_request(image: dict[str, Any], text: str) -> list[dict[str, Any]]:
    """The request in which a READ_APART model reads one image. An image sent
    with no message is read without one, and without the words about it."""
    # Without the file's path: the model read "1366x768" in a name as what
    # the picture shows.
    content = [image_part(image)]
    if not text.strip():
        return [
            {"role": "system", "content": READ_ALONE_PROMPT},
            {"role": "user", "content": content},
        ]
    if len(text) > READ_APART_CHARS:
        half = READ_APART_CHARS // 2
        text = f"{text[:half]}\n…\n{text[-half:]}"
    content.append({"type": "text", "text": f"The message: {text}"})
    return [
        {"role": "system", "content": READ_APART_PROMPT},
        {"role": "user", "content": content},
    ]


def apart_notice(image: dict[str, Any], model: str) -> str:
    """Said to the user before the model reads an image on its own."""
    return (
        f"(Reading {image.get('name', 'the image')} on its own first: with "
        f"an image, {model} takes only a short prompt.)"
    )


def cut_off_notice(image: dict[str, Any], max_tokens: int) -> str:
    """Said to the user after a reading that ended before it was done."""
    name = image.get("name", "the image")
    if image.get("cut_off") == LOOPED:
        return (
            f"(The reading of {name} was stopped before it was done, as the "
            "model began to repeat itself.)"
        )
    return (
        f"(The reading of {name} stopped at the limit of {max_tokens:,} "
        "tokens, before it was done.)"
    )


def image_part(image: dict[str, Any]) -> dict[str, Any]:
    """The image as a request's `image_url` part."""
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{image['type']};base64,{image['data']}"},
    }


def what_was_read(reply: str) -> str:
    """The reading in a reply, without thinking the server let through: with
    an image, Qwen3.5-4B-NPU thinks with thinking off, and ends it with
    </think> in the text."""
    return reply.rpartition("</think>")[2].strip()


def without_data(image: dict[str, Any]) -> dict[str, Any]:
    """The image as a saved conversation keeps it, or a dropped one: no data."""
    return {key: value for key, value in image.items() if key not in ("data", KEPT)}


def set_aside(image: dict[str, Any], data: str) -> dict[str, Any]:
    """The image with its data kept to be looked at again, and not sent."""
    return {**without_data(image), KEPT: data}


def attached_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """All the images of a conversation, in the order they came."""
    return [image for message in messages for image in message.get(KEY) or []]


def limit_kept(messages: list[dict[str, Any]]) -> None:
    """Let go of the oldest images' kept data, past MOST_KEPT in all."""
    room = MOST_KEPT
    for image in reversed(attached_images(messages)):
        room -= len(image.get(KEPT, ""))
        if room < 0:
            image.pop(KEPT, None)


def can_look_again(image: dict[str, Any]) -> bool:
    """Whether there is a picture to look at: its data, or its file. A resumed
    conversation has only the file, and an editor's image has none."""
    if "data" in image or KEPT in image:
        return True
    try:
        return "path" in image and Path(image["path"]).is_file()
    except (OSError, ValueError):
        return False


def to_look_at(images: list[dict[str, Any]], asked: str) -> dict[str, Any]:
    """The image the model asks for, with its data, to be read again.

    asked: its name, as in its `[image: ...]` note, or its place in the
    conversation. Shown `image 1`, Qwen3.5-4B-NPU asked for "1" as often
    (#306). Of two files with one name, the later one. ImageError tells the
    model what it can ask for instead.
    """
    name = asked.strip().strip("[]").removeprefix("image:").strip().lower()
    names = [str(image.get("name", "image")) for image in images]
    place = _PLACE.fullmatch(name)
    wanted = [name, re.split(r"[\\/]", name)[-1]]
    if place:
        wanted.append(f"image {place[1]}")
    found = next(
        (
            image
            for image, its_name in zip(reversed(images), reversed(names), strict=True)
            if its_name.lower() in wanted
        ),
        None,
    )
    if found is None and place and 1 <= int(place[1]) <= len(images):
        found = images[int(place[1]) - 1]
    if found is None:
        raise ImageError(
            f"there is no image {asked!r} in this conversation. It has: "
            f"{', '.join(dict.fromkeys(names))}."
        )
    if data := found.get("data") or found.get(KEPT):
        # Without the first reading, or whether that was cut off.
        bare = {k: v for k, v in found.items() if k not in ("read", "cut_off", KEPT)}
        return {**bare, "data": data}
    if can_look_again(found):
        return {**read_image(Path(found["path"])), "name": found["name"]}
    raise ImageError(
        f"{found.get('name', 'the image')} is no longer kept, so it cannot be looked "
        "at again. Ask the user to attach it again."
    )


def drop_images(message: dict[str, Any]) -> bool:
    """Take the data out of a message's images; True if there was any."""
    attached = message.get(KEY)
    if not attached or not any("data" in image for image in attached):
        return False
    message[KEY] = [without_data(image) for image in attached]
    return True


def shown_tokens(message: dict[str, Any]) -> int:
    """The tokens a message's images cost the model, as they would be sent."""
    return sum(
        image.get("tokens", MOST_IMAGE_TOKENS)
        for image in message.get(KEY) or []
        if "data" in image
    )


def notes_chars(message: dict[str, Any]) -> int:
    """The characters of the notes that stand for a message's dropped images."""
    return sum(len(note) + 1 for note in image_notes(message))


def image_notes(message: dict[str, Any]) -> list[str]:
    """The notes that stand for a message's images that are not sent."""
    return [name_note(image) for image in message.get(KEY) or [] if "data" not in image]


def with_images(
    messages: list[dict[str, Any]], reads_images: bool = True
) -> list[dict[str, Any]]:
    """The messages as the request carries them: each attached image as an
    `image_url` part before the text, or as `[image: name]` once dropped or
    for a model that reads no images. The messages given are not changed.
    An image an editor sent through `hearth serve` has no path, and goes by
    its name."""
    out: list[dict[str, Any]] = []
    for message in messages:
        attached = message.get(KEY)
        if not attached:
            out.append(message)
            continue
        sent = {key: value for key, value in message.items() if key != KEY}
        shown = [image for image in attached if "data" in image and reads_images]
        notes = [name_note(image) for image in attached if image not in shown]
        seen = [
            f"[image attached: {image.get('path') or image['name']}]" for image in shown
        ]
        text = "\n".join([*seen, str(message.get("content") or ""), *notes]).strip()
        if shown:
            sent["content"] = [
                *(image_part(image) for image in shown),
                {"type": "text", "text": text},
            ]
        else:
            sent["content"] = text
        out.append(sent)
    return out


def part_tokens(content: list[Any]) -> tuple[int, int]:
    """For content given as parts, as `hearth serve` passes through: the
    characters of its text, and the tokens of its images."""
    chars = tokens = 0
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            chars += len(str(part.get("text", "")))
        elif part.get("type") == "image_url":
            tokens += MOST_IMAGE_TOKENS
    return chars, tokens


def short_data(value: Any) -> Any:
    """A request body for the debug log, with each image's base64 data cut
    to its size: Ollama's `images`, and `data:` addresses."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key == "images" and isinstance(item, list):
                out[key] = [_short(each) for each in item]
            else:
                out[key] = short_data(item)
        return out
    if isinstance(value, list):
        return [short_data(item) for item in value]
    if isinstance(value, str) and value.startswith("data:") and "base64," in value:
        head, _, data = value.partition("base64,")
        return f"{head}base64,<{len(data):,} characters>"
    return value


def _short(item: Any) -> Any:
    return (
        f"<image, {len(item):,} characters of base64>"
        if isinstance(item, str)
        else item
    )


def as_saved(message: dict[str, Any]) -> dict[str, Any]:
    """The message as a saved conversation keeps it: its images without data."""
    if not message.get(KEY):
        return message
    return {**message, KEY: [without_data(image) for image in message[KEY]]}
