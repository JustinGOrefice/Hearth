"""Images attached to a message (#169)."""

from __future__ import annotations

import base64
import io
import json
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

import httpx
import pytest

from hearth import cli, images, sessions
from hearth.agent import Agent, estimate_tokens
from hearth.config import Settings
from hearth.images import (
    ImageError,
    as_path,
    dimensions,
    image_paths,
    image_tokens,
    image_type,
    read_image,
    short_data,
    with_images,
)
from hearth.llm import REPETITION, Completion, LemonadeClient, ServerError
from hearth.permissions import PermissionPolicy

from .test_assistant_agent import FakeModel, RecordingUI, call
from .test_assistant_cli import fake_lemonade
from .test_ollama import client_for, fake_ollama, sent

# -- pictures, made by hand: no library writes images here --------------------


def png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = b"".join(b"\x00" + b"\x80" * (3 * width) for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def jpeg(width: int, height: int) -> bytes:
    """The start of a JPEG: an APP0 segment, then the frame that gives the size."""
    app0 = (
        b"\xff\xe0"
        + struct.pack(">H", 16)
        + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    )
    frame = b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, height, width, 3) + b"\x00" * 9
    return b"\xff\xd8" + app0 + frame + b"\xff\xd9"


def gif(width: int, height: int) -> bytes:
    return b"GIF89a" + struct.pack("<HH", width, height) + b"\x00" * 8


def bmp(width: int, height: int) -> bytes:
    # A negative height: rows stored top first.
    return b"BM" + b"\x00" * 16 + struct.pack("<ii", width, -height) + b"\x00" * 8


def webp(kind: bytes, width: int, height: int) -> bytes:
    if kind == b"VP8X":
        body = (
            b"\x00" * 4
            + (width - 1).to_bytes(3, "little")
            + (height - 1).to_bytes(3, "little")
        )
    elif kind == b"VP8L":
        bits = (width - 1) | ((height - 1) << 14)
        body = b"\x2f" + bits.to_bytes(4, "little")
    else:
        body = b"\x00\x00\x00\x9d\x01\x2a" + struct.pack("<HH", width, height)
    chunk = kind + struct.pack("<I", len(body)) + body
    return b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk


@pytest.mark.parametrize(
    ("data", "kind", "size"),
    [
        (png(40, 30), "image/png", (40, 30)),
        (jpeg(640, 480), "image/jpeg", (640, 480)),
        (gif(40, 30), "image/gif", (40, 30)),
        (bmp(40, 30), "image/bmp", (40, 30)),
        (webp(b"VP8X", 1920, 1080), "image/webp", (1920, 1080)),
        (webp(b"VP8L", 1366, 768), "image/webp", (1366, 768)),
        (webp(b"VP8 ", 800, 600), "image/webp", (800, 600)),
    ],
)
def test_the_type_and_size_come_from_the_header(
    data: bytes, kind: str, size: tuple[int, int]
) -> None:
    assert image_type(data[:32]) == kind
    assert dimensions(data, kind) == size


def test_not_an_image_or_a_cut_header() -> None:
    assert image_type(b"hello world, this is text") is None
    assert image_type(b"%PDF-1.7") is None
    assert dimensions(b"\x89PNG\r\n\x1a\n", "image/png") is None
    assert dimensions(b"\xff\xd8\xff\xe0", "image/jpeg") is None


@pytest.mark.parametrize(
    "data",
    [
        png(40, 30),
        jpeg(640, 480),
        gif(40, 30),
        bmp(40, 30),
        webp(b"VP8X", 1920, 1080),
        webp(b"VP8L", 1366, 768),
        webp(b"VP8 ", 800, 600),
    ],
    ids=["png", "jpeg", "gif", "bmp", "webp-vp8x", "webp-vp8l", "webp-vp8"],
)
def test_a_file_cut_short_anywhere_has_no_size_rather_than_an_error(
    data: bytes,
) -> None:
    kind = image_type(data[:32])
    assert kind is not None
    full = dimensions(data, kind)
    for end in range(len(data)):
        assert dimensions(data[:end], kind) in (None, full), end


def test_a_webp_that_ends_in_its_lossless_header_is_still_attached(
    tmp_path: Path,
) -> None:
    """At the most it could cost, as a review found it raised instead."""
    (tmp_path / "cut.webp").write_bytes(b"RIFF\0\0\0\0WEBPVP8L\0\0\0\0\x2f\x01")
    image = read_image(tmp_path / "cut.webp")
    assert image["tokens"] == images.MOST_IMAGE_TOKENS


def test_the_cost_follows_what_ollama_charged() -> None:
    """Measured on bonsai-2:27b and ornith-1.5:9b (#169)."""
    assert image_tokens((1920, 1080)) == 2042
    assert image_tokens((1366, 768)) == 1034
    assert image_tokens((512, 512)) == 258
    assert image_tokens((64, 64)) == 11
    assert image_tokens((4000, 3000)) == images.MOST_IMAGE_TOKENS
    assert image_tokens(None) == images.MOST_IMAGE_TOKENS


def test_read_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    picture = tmp_path / "chart.png"
    picture.write_bytes(png(1920, 1080))
    image = read_image(picture)
    assert image["name"] == "chart.png" and image["type"] == "image/png"
    assert (image["width"], image["height"], image["tokens"]) == (1920, 1080, 2042)
    assert base64.b64decode(image["data"]) == picture.read_bytes()

    (tmp_path / "notes.png").write_text("not a picture")
    with pytest.raises(ImageError, match="not an image Hearth can attach"):
        read_image(tmp_path / "notes.png")
    with pytest.raises(ImageError, match="There is no file at"):
        read_image(tmp_path / "gone.png")
    with pytest.raises(ImageError, match="is not a file"):
        read_image(tmp_path)
    big = tmp_path / "big.png"
    big.write_bytes(png(4, 4) + b"\x00" * (3 * 1024 * 1024 // 2))
    monkeypatch.setattr(images, "MAX_IMAGE_BYTES", 1024 * 1024)
    with pytest.raises(
        ImageError, match=r"big\.png is 1\.5 MB, and an image can be at most 1 MB"
    ):
        read_image(big)


def data_url(data: bytes, kind: str = "image/png") -> str:
    return f"data:{kind};base64,{base64.b64encode(data).decode('ascii')}"


def test_an_image_sent_as_a_data_url() -> None:
    """As an editor sends one to `hearth serve`'s agent (#306)."""
    image = images.from_data_url(data_url(png(1920, 1080)), "image 1")
    assert image == {
        "name": "image 1",
        "type": "image/png",
        "width": 1920,
        "height": 1080,
        "tokens": 2042,
        "data": base64.b64encode(png(1920, 1080)).decode("ascii"),
    }
    # The type is the one its bytes have, whatever the URL says, and base64
    # broken into lines is read.
    encoded = base64.encodebytes(jpeg(640, 480)).decode("ascii")
    photo = images.from_data_url(f"data:image/png;base64,{encoded}", "image 2")
    assert photo["type"] == "image/jpeg" and photo["tokens"] == 302
    assert base64.b64decode(photo["data"]) == jpeg(640, 480)


@pytest.mark.parametrize(
    ("url", "error"),
    [
        ("https://example.com/cat.png", "image 1 is not a data: URL"),
        ("data:image/png;base64", "image 1 is not a data: URL"),
        ("data:image/png,%89PNG", "image 1 is a data: URL without base64"),
        ("data:image/png;base64,not base64!", "image 1 is not valid base64"),
        ("data:image/png;base64,QUJ", "image 1 is not valid base64"),
        (
            data_url(b"some text, not a picture", "text/plain"),
            r"image 1 is not an image Hearth can attach \(PNG, JPEG",
        ),
    ],
    ids=["https", "no-data", "not-base64", "bad-base64", "cut-base64", "text"],
)
def test_a_data_url_that_is_not_an_image_is_refused(url: str, error: str) -> None:
    with pytest.raises(ImageError, match=error):
        images.from_data_url(url, "image 1")


def test_a_data_url_past_the_limit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(images, "MAX_IMAGE_BYTES", 1024 * 1024)
    big = png(4, 4) + b"\x00" * (3 * 1024 * 1024 // 2)
    with pytest.raises(
        ImageError, match=r"image 1 is 1\.5 MB, and an image can be at most 1 MB"
    ):
        images.from_data_url(data_url(big), "image 1")


def test_paths_in_a_message(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(png(4, 4))
    (tmp_path / "my photo.jpg").write_bytes(jpeg(4, 4))
    (tmp_path / "notes.txt").write_text("x")
    text = (
        "look at a.png, and "
        f"'{tmp_path / 'my photo.jpg'}' and {tmp_path}/my\\ photo.jpg "
        f"and {(tmp_path / 'my photo.jpg').as_uri()} "
        "but not notes.txt or missing.png"
    )
    assert image_paths(text, tmp_path) == [
        (tmp_path / "a.png").resolve(),
        (tmp_path / "my photo.jpg").resolve(),
    ]
    assert image_paths("nothing here", tmp_path) == []


@pytest.mark.skipif(sys.platform == "win32", reason="WSL's paths are Linux paths")
def test_a_windows_path_on_wsl_is_the_file_under_mnt(tmp_path: Path) -> None:
    assert as_path(r"C:\Users\me\Pictures\a.png", tmp_path, wsl=True) == Path(
        "/mnt/c/Users/me/Pictures/a.png"
    )


def test_a_path_from_home_or_the_working_folder(tmp_path: Path) -> None:
    assert as_path("~/a.png", tmp_path) == Path.home() / "a.png"
    assert as_path("b.png", tmp_path) == tmp_path / "b.png"


def picture(name: str = "chart.png", tokens: int = 2042) -> dict[str, Any]:
    return {
        "path": f"/pics/{name}",
        "name": name,
        "type": "image/png",
        "width": 1920,
        "height": 1080,
        "tokens": tokens,
        "data": "QUJD" * 250_000,  # a million characters
    }


def test_the_request_carries_the_image_before_its_text() -> None:
    stored = [{"role": "user", "content": "what is this?", "attached": [picture()]}]
    request = with_images(stored)
    assert request[0]["content"] == [
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + "QUJD" * 250_000},
        },
        {"type": "text", "text": "[image attached: /pics/chart.png]\nwhat is this?"},
    ]
    assert "attached" not in request[0]
    assert stored[0]["content"] == "what is this?" and "attached" in stored[0]

    # An image an editor sent has no path, and goes by its name.
    sent = images.from_data_url(data_url(png(4, 4)), "image 1")
    editor = with_images([{"role": "user", "content": "and this?", "attached": [sent]}])
    assert editor[0]["content"][1] == {
        "type": "text",
        "text": "[image attached: image 1]\nand this?",
    }


def test_a_dropped_image_or_a_model_without_eyes_gets_the_name() -> None:
    dropped = [
        {
            "role": "user",
            "content": "and this?",
            "attached": [images.without_data(picture())],
        }
    ]
    assert with_images(dropped)[0]["content"] == "and this?\n[image: chart.png]"
    shown = [{"role": "user", "content": "this?", "attached": [picture()]}]
    assert (
        with_images(shown, reads_images=False)[0]["content"]
        == "this?\n[image: chart.png]"
    )


def test_an_image_counts_its_cost_not_its_base64() -> None:
    message = {"role": "user", "content": "what is this?", "attached": [picture()]}
    assert 2042 < estimate_tokens([message]) < 2100
    images.drop_images(message)
    assert estimate_tokens([message]) < 20
    # As hearth serve passes them through: parts, of an unknown size.
    parts = {
        "role": "user",
        "content": with_images([{**message, "attached": [picture()]}])[0]["content"],
    }
    assert estimate_tokens([parts]) < images.MOST_IMAGE_TOKENS + 50


def test_the_debug_log_gets_the_size_of_an_image_not_its_data() -> None:
    body = {
        "messages": [
            {"role": "user", "content": "x", "images": ["QUJD" * 1000]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,QUJD"},
                    }
                ],
            },
        ]
    }
    short = json.dumps(short_data(body))
    assert "QUJDQUJD" not in short
    assert "<image, 4,000 characters of base64>" in short
    assert "data:image/png;base64,<4 characters>" in short
    assert body["messages"][0]["images"] == ["QUJD" * 1000]


def test_a_saved_conversation_keeps_the_path_and_not_the_data(tmp_path: Path) -> None:
    session = sessions.Session(cwd=tmp_path)
    session.messages = [
        {"role": "user", "content": "what is this?", "attached": [picture()]}
    ]
    path = sessions.save(session, tmp_path / "sessions")
    assert "QUJD" not in path.read_text(encoding="utf-8")
    (saved,) = sessions.load(path).messages[0]["attached"]
    assert saved["path"] == "/pics/chart.png" and "data" not in saved
    assert session.messages[0]["attached"][0]["data"]


# -- the agent -----------------------------------------------------------------


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # A model that gets its images in the request itself. The default,
    # Qwen3.5-4B-NPU, reads them apart (READ_APART), tested on its own below.
    return Settings(home=tmp_path / "home", max_steps=5, model="Qwen3.5-4B-GGUF")


def agent_for(model: FakeModel, settings: Settings, cwd: Path) -> Agent:
    return Agent(
        client=model,
        settings=settings,
        policy=PermissionPolicy("auto"),
        cwd=cwd,
        ui=RecordingUI(),
    )


def reply(text: str) -> Completion:
    return Completion(content=text, tool_calls=[], finish_reason="stop")


def first_question(request: list[dict[str, Any]]) -> Any:
    return next(m for m in request if m["role"] == "user")["content"]


def test_an_image_goes_with_its_turn_and_the_next_and_then_its_name(
    settings: Settings, tmp_path: Path
) -> None:
    model = FakeModel(reply("A bar chart."), reply("Sales."), reply("Yes."))
    agent = agent_for(model, settings, tmp_path)
    agent.run("what is this?", [picture()])
    agent.run("what does it show?")
    agent.run("anything else?")
    first, second, third = (first_question(r) for r in model.requests)
    assert isinstance(first, list) and first[0]["type"] == "image_url"
    assert isinstance(second, list), "a follow-up still sees the image"
    assert third == "what is this?\n[image: chart.png]"
    assert agent.messages[0]["content"] == "what is this?"


def test_old_images_go_first_when_the_conversation_is_over_the_budget(
    settings: Settings, tmp_path: Path
) -> None:
    settings.context_budget = 4000
    model = FakeModel(reply("A bar chart."), reply("Fine."))
    agent = agent_for(model, settings, tmp_path)
    agent.run("what is this?", [picture(tokens=3500)])
    agent.run("thanks")
    request = model.requests[1]
    assert first_question(request) == "what is this?\n[image: chart.png]"
    assert any(m.get("content") == "A bar chart." for m in request), "the turn stays"
    assert "data" in agent.messages[0]["attached"][0], "only the request drops it"


READING = "A bar chart: sales rose in May."
SEEN = (
    "what does it show?\n[image: chart.png. You read it on its own first, "
    f"and saw:\n{READING}\n]"
)


def test_the_npu_model_reads_each_image_on_its_own_first(
    settings: Settings, tmp_path: Path
) -> None:
    """Its server takes at most 4,096 tokens of prompt with an image, and
    Hearth's own prompt is about 2,400 of them."""
    settings.model = "Qwen3.5-4B-NPU"
    model = FakeModel(
        # With an image, it thinks with thinking off, and says so in the text.
        reply(f"The user wants the chart read.</think>\n\n{READING}"),
        reply("A table of May's sales."),
        reply("Sales rose in May."),
        reply("No."),
    )
    agent = agent_for(model, settings, tmp_path)
    assert agent.run("what does it show?", [picture(), picture("table.png")])
    agent.run("anything else?")
    chart, table, answer, follow_up = model.requests
    assert [m["content"] for m in chart if m["role"] == "system"] == [
        images.READ_APART_PROMPT
    ], "a short prompt, without Hearth's own"
    parts = first_question(chart)
    assert parts[0]["type"] == "image_url"
    assert parts[-1]["text"] == ("The message: what does it show?")
    assert first_question(table)[0]["type"] == "image_url"
    assert first_question(answer).startswith(SEEN), "what it read, as text"
    assert "[image: table.png. You read it on its own first" in first_question(answer)
    assert first_question(follow_up).startswith(SEEN)
    assert (
        "notice",
        "(Reading chart.png on its own first: with an image, "
        "Qwen3.5-4B-NPU takes only a short prompt.)",
    ) in agent.ui.events
    kept = agent.messages[0]["attached"][0]
    assert "data" not in kept and kept["read"] == READING
    saved = images.as_saved(agent.messages[0])["attached"][0]
    assert saved["read"] == READING and "QUJD" not in json.dumps(saved)


def test_an_image_shown_to_another_model_goes_as_its_name_after_a_switch(
    settings: Settings, tmp_path: Path
) -> None:
    """In the request it would pass the NPU server's 4,096 tokens."""
    model = FakeModel(reply("A bar chart."), reply("Sales."))
    agent = agent_for(model, settings, tmp_path)
    agent.run("what is this?", [picture()])
    assert "data" in agent.messages[0]["attached"][0]
    agent.settings.model = "Qwen3.5-4B-NPU"  # as /model does
    agent.run("what does it show?")
    request = model.requests[1]
    assert first_question(request) == "what is this?\n[image: chart.png]"
    assert not any(isinstance(m.get("content"), list) for m in request)
    assert "data" not in agent.messages[0]["attached"][0]


def test_a_reading_that_fails_leaves_no_message(
    settings: Settings, tmp_path: Path
) -> None:
    """Else the image would go again with the next message, and fail again."""
    settings.model = "Qwen3.5-4B-NPU"
    model = FakeModel(ServerError("Lemonade error: Failed to load image"))
    agent = agent_for(model, settings, tmp_path)
    with pytest.raises(ServerError):
        agent.run("what does it show?", [picture()])
    assert agent.messages == []


@pytest.mark.parametrize(
    ("thinking", "thought", "said", "kept", "note"),
    [
        # Thinking off: the server's thinking comes in the text, and with no
        # </think> yet, none of it is a reading.
        (
            False,
            "",
            "The user wants the chart read. Maybe the bars are",
            "",
            "(nothing: the reading stopped at the token limit before it began)",
        ),
        (
            False,
            "",
            "Thinking.</think>\n\nA bar chart: sales",
            "A bar chart: sales",
            "A bar chart: sales\n(The reading stopped there, at the token limit.)",
        ),
        # Thinking on: the client sets the thinking apart once it has ended,
        # and what is left is the reading. Until then it is in the text.
        (
            True,
            "Thinking.",
            "A bar chart: sales",
            "A bar chart: sales",
            "A bar chart: sales\n(The reading stopped there, at the token limit.)",
        ),
        (
            True,
            "",
            "The user wants the chart read. Maybe the bars are",
            "",
            "(nothing: the reading stopped at the token limit before it began)",
        ),
    ],
)
def test_a_reading_cut_off_at_the_token_limit_says_so(
    settings: Settings,
    tmp_path: Path,
    thinking: bool,
    thought: str,
    said: str,
    kept: str,
    note: str,
) -> None:
    """The image's data is gone once read: thinking kept as the reading
    would stand for the picture for the rest of the conversation."""
    settings.model = "Qwen3.5-4B-NPU"
    settings.thinking = thinking
    cut = Completion(content=said, reasoning=thought, finish_reason="length")
    model = FakeModel(cut, reply("I could not read it."))
    agent = agent_for(model, settings, tmp_path)
    agent.run("what does it show?", [picture()])
    kept_image = agent.messages[0]["attached"][0]
    assert kept_image["read"] == kept and kept_image["cut_off"] is True
    assert first_question(model.requests[1]) == (
        "what does it show?\n[image: chart.png. You read it on its own first, "
        f"and saw:\n{note}\n]"
    )
    assert (
        "notice",
        "(The reading of chart.png stopped at the limit of 2,048 tokens, "
        "before it was done.)",
    ) in agent.ui.events


@pytest.mark.parametrize(
    ("said", "seen"),
    [
        # With no </think> yet it is all thinking, and none of it a reading.
        ("A look.", "(nothing: you began to repeat yourself before the reading began)"),
        (
            "A look.</think>\n\nA chart.",
            "A chart.\n(The reading stopped there, as it began to repeat itself.)",
        ),
    ],
    ids=["in-the-thinking", "in-the-reading"],
)
def test_a_reading_that_repeats_itself_is_not_taken_as_done(
    settings: Settings, tmp_path: Path, said: str, seen: str
) -> None:
    settings.model = "Qwen3.5-4B-NPU"
    looped = Completion(content=said, finish_reason=REPETITION)
    model = FakeModel(looped, reply("I can't say."))
    agent = agent_for(model, settings, tmp_path)
    agent.run("what is this?", [picture()])
    assert first_question(model.requests[1]) == (
        f"what is this?\n[image: chart.png. You read it on its own first, and saw:\n"
        f"{seen}\n]"
    )
    assert (
        "notice",
        "(The reading of chart.png was stopped before it was done, as the model "
        "began to repeat itself.)",
    ) in agent.ui.events


class OfferedModel(FakeModel):
    """Also keeps which tools each request offered."""

    def __init__(self, *replies: Completion | BaseException) -> None:
        super().__init__(*replies)
        self.offered: list[list[str]] = []

    def chat(self, messages, *, tools=None, **kwargs):
        self.offered.append([tool["function"]["name"] for tool in tools or []])
        return super().chat(messages, tools=tools, **kwargs)


def look(image: Any, question: str = "How many bars are there?") -> Completion:
    return Completion(
        content="",
        tool_calls=[call("view_image", image=image, question=question)],
        finish_reason="tool_calls",
    )


def test_the_npu_model_can_look_again_at_an_earlier_image(
    settings: Settings, tmp_path: Path
) -> None:
    """Asked more about a picture, it said it could not see images (#306)."""
    settings.model = "Qwen3.5-4B-NPU"
    model = OfferedModel(
        reply(f"Thinking.</think>\n\n{READING}"),
        reply("Sales rose in May."),
        look("chart.png"),
        reply("Counting.</think>\n\nThere are five bars."),
        reply("Five."),
    )
    agent = agent_for(model, settings, tmp_path)
    agent.run("what does it show?", [picture()])
    before = estimate_tokens(agent.messages)
    assert before < 1000, "the picture that is kept is not counted"
    assert agent.run("and how many bars?") == "Five."
    first, answer, asks, again, last = model.requests
    # Not for the message the image came with: it was just read for that.
    assert ["view_image" in tools for tools in model.offered] == [
        False, False, True, False, True,
    ]  # fmt: skip
    assert again == [
        {"role": "system", "content": images.READ_APART_PROMPT},
        {
            "role": "user",
            "content": [
                images.image_part(picture()),
                {"type": "text", "text": "The message: How many bars are there?"},
            ],
        },
    ], "the picture itself, in a short request of its own"
    assert last[-1]["role"] == "tool"
    assert last[-1]["content"] == "There are five bars.", "without the thinking"
    assert "QUJD" not in json.dumps([answer, asks, last]), "never in the conversation"
    assert (
        "start",
        "view_image",
        "chart.png: How many bars are there?",
    ) in agent.ui.events
    assert "QUJD" not in json.dumps([images.as_saved(m) for m in agent.messages])


def test_view_image_is_offered_only_while_there_is_an_image_to_look_at(
    settings: Settings, tmp_path: Path
) -> None:
    settings.model = "Qwen3.5-4B-NPU"
    model = OfferedModel(
        reply("Hello."), reply(READING), *(reply("Fine.") for _ in range(5))
    )
    agent = agent_for(model, settings, tmp_path)
    agent.run("hi")
    agent.run("what is this?", [picture()])
    assert not any("view_image" in tools for tools in model.offered)
    agent.run("and now?")
    assert "view_image" in model.offered[-1]
    # A model that is shown the image itself needs no tool for it.
    settings.model = "Qwen3.5-4B-GGUF"
    agent.run("and now?")
    assert "view_image" not in model.offered[-1]
    settings.model = "Qwen3.5-4B-NPU"
    agent.run("and now?")
    assert "view_image" in model.offered[-1]
    agent.reset()
    agent.run("hi")
    assert "view_image" not in model.offered[-1]


def test_a_resumed_conversation_looks_at_the_images_file(
    settings: Settings, tmp_path: Path
) -> None:
    """A saved conversation has the image's path and not its data."""
    settings.model = "Qwen3.5-4B-NPU"
    file = tmp_path / "chart.png"
    file.write_bytes(png(40, 30))
    message = {"role": "user", "content": "?", "attached": [read_image(file)]}
    model = OfferedModel(
        look("chart.png"), reply("Grey."), reply("Grey."), reply("Gone.")
    )
    agent = agent_for(model, settings, tmp_path)
    agent.messages = [images.as_saved(message), {"role": "assistant", "content": "A."}]
    agent.run("what colour is it?")
    assert first_question(model.requests[1])[0] == images.image_part(read_image(file))
    # With the file gone, there is nothing left to look at.
    file.unlink()
    agent.run("and now?")
    assert "view_image" not in model.offered[-1]


SHOTS = [
    {"name": "image 1", "kept": "one"},
    {"name": "image 2"},
    {"name": "image 3", "kept": "three"},
]
FILES = [
    {"name": "shot.png", "kept": "old"},
    {"name": "Chart.png", "kept": "chart"},
    {"name": "shot.png", "kept": "new"},
]


@pytest.mark.parametrize(
    ("held", "asked", "data"),
    [
        (SHOTS, "image 1", "one"),
        (SHOTS, "1", "one"),
        (SHOTS, "Image 3", "three"),
        (SHOTS, "[image: image 3]", "three"),
        (FILES, "chart.png", "chart"),
        (FILES, "C:\\pics\\Chart.png", "chart"),
        (FILES, "shot.png", "new"),  # the later of two with one name
        (FILES, "image 1", "old"),  # its place
        (FILES, "#2", "chart"),
    ],
)
def test_the_image_the_model_asks_for(
    held: list[dict[str, Any]], asked: str, data: str
) -> None:
    """Shown "image 1", Qwen3.5-4B-NPU asked for "1" as often (#306)."""
    assert images.to_look_at(held, asked)["data"] == data


@pytest.mark.parametrize(
    ("asked", "error"),
    [
        (
            "image 4",
            "Error: there is no image 'image 4' in this conversation. It has: "
            "image 1, image 2, image 3.",
        ),
        (
            "2",
            "Error: image 2 is no longer kept, so it cannot be looked at again. "
            "Ask the user to attach it again.",
        ),
    ],
)
def test_an_image_that_cannot_be_looked_at_says_why(
    settings: Settings, tmp_path: Path, asked: str, error: str
) -> None:
    settings.model = "Qwen3.5-4B-NPU"
    model = FakeModel(look(asked), reply("I can't."))
    agent = agent_for(model, settings, tmp_path)
    agent.messages = [
        {"role": "user", "content": "?", "attached": [dict(shot) for shot in SHOTS]},
        {"role": "assistant", "content": "Three pictures."},
    ]
    agent.run("what is in it?")
    assert len(model.requests) == 2, "no picture is read"
    assert model.requests[1][-1]["content"] == error


def test_a_second_look_cut_off_at_the_token_limit_says_so(
    settings: Settings, tmp_path: Path
) -> None:
    settings.model = "Qwen3.5-4B-NPU"
    cut = Completion(content="Thinking.</think>\n\nFive", finish_reason="length")
    model = FakeModel(reply(READING), reply("Sales."), look("1"), cut, reply("Five?"))
    agent = agent_for(model, settings, tmp_path)
    agent.run("what does it show?", [picture()])
    agent.run("how many bars?")
    assert model.requests[-1][-1]["content"] == (
        "Five\n(The reading stopped there, at the token limit.)"
    )
    assert (
        "notice",
        "(The reading of chart.png stopped at the limit of 2,048 tokens, "
        "before it was done.)",
    ) in agent.ui.events


def test_a_whole_second_look_after_a_reading_that_was_cut_off(
    settings: Settings, tmp_path: Path
) -> None:
    settings.model = "Qwen3.5-4B-NPU"
    cut = Completion(content="Thinking.</think>\n\nBars", finish_reason="length")
    model = FakeModel(cut, reply("Bars."), look("1"), reply("Five."), reply("Five."))
    agent = agent_for(model, settings, tmp_path)
    agent.run("what does it show?", [picture()])
    agent.run("how many bars?")
    assert model.requests[-1][-1]["content"] == "Five."


def test_only_so_much_of_the_images_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """The newest: hearth serve holds four chats for half an hour."""
    monkeypatch.setattr(images, "MOST_KEPT", 10)
    messages = [
        {"role": "user", "attached": [{"name": "a", "kept": "x"}]},
        {"role": "assistant", "content": "Yes."},
        {
            "role": "user",
            "attached": [{"name": name, "kept": "x" * 5} for name in "bcd"],
        },
    ]
    images.limit_kept(messages)
    held = images.attached_images(messages)
    assert [image["name"] for image in held if "kept" in image] == ["c", "d"]


def test_what_was_read() -> None:
    assert images.what_was_read("Thinking.</think>\n\nA chart.") == "A chart."
    assert images.what_was_read("A chart.\n") == "A chart."
    assert images.name_note({"name": "a.png", "read": ""}) == (
        "[image: a.png. You read it on its own first, and saw:\n"
        "(nothing: the reading came back empty)\n]"
    )


def test_a_long_message_is_cut_for_the_reading() -> None:
    """An editor puts the files attached first and the question last (#306)."""
    asks = f"See the file.{'x' * 5000}What does the picture say?"
    text = first_question(images.apart_request(picture(), asks))[-1]["text"]
    assert text.startswith("The message: See the file.xxx")
    assert text.endswith("xxxWhat does the picture say?") and "x\n…\nx" in text
    assert len(text) < images.READ_APART_CHARS + 100


@pytest.mark.parametrize("text", ["", " \n"])
def test_an_image_with_no_message_is_read_without_one(text: str) -> None:
    """An editor can send an image alone (#306): the reading gets no empty
    "The message:" to read it for."""
    image = picture()
    assert images.apart_request(image, text) == [
        {"role": "system", "content": images.READ_ALONE_PROMPT},
        {"role": "user", "content": [images.image_part(image)]},
    ]


def test_a_model_that_reads_no_images_gets_their_names(
    settings: Settings, tmp_path: Path
) -> None:
    model = FakeModel(reply("I can't see images."))
    agent = agent_for(model, settings, tmp_path)
    agent.reads_images = False
    agent.run("what is this?", [picture()])
    assert first_question(model.requests[0]) == "what is this?\n[image: chart.png]"


def test_ollama_gets_the_image_in_its_own_form(
    settings: Settings, tmp_path: Path
) -> None:
    requests: list[httpx.Request] = []
    client = client_for(fake_ollama(requests=requests))
    agent = Agent(
        client=client,
        settings=settings,
        policy=PermissionPolicy("auto"),
        cwd=tmp_path,
        ui=RecordingUI(),
    )
    (tmp_path / "chart.png").write_bytes(png(40, 30))
    agent.run("what is this?", [read_image(tmp_path / "chart.png")])
    question = next(
        m for m in sent(requests, "/api/chat")["messages"] if m["role"] == "user"
    )
    assert question["images"] == [base64.b64encode(png(40, 30)).decode()]
    assert question["content"].endswith("what is this?")


# -- the terminal --------------------------------------------------------------


class Models:
    """A server's list of models, as both clients give it."""

    name = "Ollama"

    def __init__(self, models: list[dict[str, Any]] | None = None) -> None:
        self.models = models

    def list_models(self) -> list[dict[str, Any]]:
        if self.models is None:
            raise httpx.ConnectError("down")
        return self.models


SERVER = Models(
    [
        {"id": "seer:latest", "labels": ["completion", "vision", "tools"]},
        {"id": "plain", "labels": ["completion", "tools"]},
        {"id": "quiet"},
    ]
)


def test_whether_a_model_reads_images() -> None:
    assert images.reads_images(SERVER, "seer") is True
    assert images.reads_images(SERVER, "seer:latest") is True
    assert images.reads_images(SERVER, "plain") is False
    assert images.reads_images(SERVER, "quiet") is None
    assert images.reads_images(SERVER, "missing") is None
    assert images.reads_images(Models(None), "seer") is None


# Lemonade's entries for models #169 tried on the NPU machine.
LEMONADE = Models(
    [
        {
            "id": "Qwen3.5-4B-NPU",
            "recipe": "ryzenai-llm",
            "labels": ["chat", "reasoning"],
        },
        {"id": "Phi-4-NPU", "recipe": "ryzenai-llm", "labels": ["chat"]},
        {
            "id": "Qwen3.5-4B-GGUF",
            "recipe": "llamacpp",
            "labels": ["chat", "vision", "tool-calling"],
        },
    ]
)


def test_the_npu_model_reads_images_though_lemonade_does_not_say() -> None:
    assert images.reads_images(LEMONADE, "Qwen3.5-4B-NPU") is True
    assert images.reads_images(LEMONADE, "Phi-4-NPU") is False
    assert images.image_readers(LEMONADE) == [
        "Qwen3.5-4B-NPU",
        "Qwen3.5-4B-GGUF",
    ]


def test_only_a_webp_for_llama_cpp_is_refused() -> None:
    entry = images._entry(LEMONADE, "Qwen3.5-4B-GGUF")
    shot = {"name": "image 1", "type": "image/webp"}
    with pytest.raises(ImageError, match="so image 1 was not attached"):
        images.refuse_webp(shot, "Qwen3.5-4B-GGUF", entry)
    images.refuse_webp({**shot, "type": "image/png"}, "Qwen3.5-4B-GGUF", entry)
    # Where the server does not say what runs the model, the image is taken.
    images.refuse_webp(shot, "Qwen3.5-4B-GGUF", None)
    images.refuse_webp(shot, "Qwen3.5-4B-GGUF", {"id": "Qwen3.5-4B-GGUF"})


def test_a_messages_images_can_take_half_the_budget_and_no_more() -> None:
    shots = [{"tokens": 2000}, {"tokens": 1000}]
    assert images.over_half(shots, 6000) is None
    assert images.over_half([*shots, {"tokens": 11}], 6000) == (
        "about 3,011 tokens, more than half of the 6,000 that go to the model"
    )


def test_models_shows_vision_beside_the_npu_model(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    agent = agent_for(FakeModel(), settings, tmp_path)
    assert cli.handle_command("/models", agent, LEMONADE, ui)  # type: ignore[arg-type]
    assert "Qwen3.5-4B-NPU  [ryzenai-llm] chat, reasoning, vision\n" in said(ui)
    assert "Phi-4-NPU  [ryzenai-llm] chat\n" in said(ui)
    assert "Qwen3.5-4B-GGUF  [llamacpp] chat, vision, tool-calling\n" in said(ui)


@pytest.mark.parametrize(
    ("server", "model", "taken"),
    [
        (LEMONADE, "Qwen3.5-4B-GGUF", False),
        (LEMONADE, "Qwen3.5-4B-NPU", True),
        (SERVER, "seer", True),
    ],
)
def test_a_webp_is_refused_where_llama_cpp_would_fail_on_it(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    server: Models,
    model: str,
    taken: bool,
) -> None:
    agent = agent_for(FakeModel(), settings, tmp_path)
    agent.settings.model = model
    (tmp_path / "shot.webp").write_bytes(webp(b"VP8L", 1366, 768))
    (tmp_path / "shot.png").write_bytes(png(40, 30))
    pending: list[dict[str, Any]] = []
    cli.image_command("shot.webp", agent, server, ui, pending)  # type: ignore[arg-type]
    if taken:
        assert [image["name"] for image in pending] == ["shot.webp"]
        return
    assert pending == []
    assert (
        "Qwen3.5-4B-GGUF runs on llama.cpp, which cannot read WebP images, so "
        "shot.webp was not attached. Save it as a PNG or JPEG, and attach that."
    ) in said(ui)
    cli.image_command("shot.png", agent, server, ui, pending)  # type: ignore[arg-type]
    assert [image["name"] for image in pending] == ["shot.png"]


@pytest.fixture
def ui() -> cli.TerminalUI:
    return cli.TerminalUI(out=io.StringIO(), color=False)


def said(ui: cli.TerminalUI) -> str:
    assert isinstance(ui.out, io.StringIO)
    return ui.out.getvalue()


def test_the_image_command(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    agent = agent_for(FakeModel(), settings, tmp_path)
    (tmp_path / "chart.png").write_bytes(png(40, 30))
    (tmp_path / "notes.txt").write_text("x")
    pending: list[dict[str, Any]] = []

    def run(arg: str) -> str | None:
        return cli.image_command(arg, agent, SERVER, ui, pending)  # type: ignore[arg-type]

    assert run("") is None and "Usage: /image PATH [question]" in said(ui)
    assert run("chart.png") is None
    assert "Attached chart.png (40×30, about 11 tokens)." in said(ui)
    assert "It goes with your next message." in said(ui)
    assert run("") is None and "Attached for your next message: chart.png" in said(ui)
    assert run("clear") is None and pending == []
    assert run(f"'{tmp_path / 'chart.png'}' what is in it?") == "what is in it?"
    assert [image["name"] for image in pending] == ["chart.png"]
    assert run("notes.txt") is None and "not an image Hearth can attach" in said(ui)
    assert run("gone.png") is None and "There is no file at" in said(ui)


def test_the_image_command_refuses_for_a_model_that_reads_none(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    agent = agent_for(FakeModel(), settings, tmp_path)
    agent.reads_images = False
    (tmp_path / "chart.png").write_bytes(png(40, 30))
    pending: list[dict[str, Any]] = []
    assert (
        cli.image_command("chart.png what is it?", agent, SERVER, ui, pending) is None
    )  # type: ignore[arg-type]
    assert pending == []
    assert (
        f"{settings.model} does not read images, so chart.png was not attached. "
        "Models here that do: seer:latest. /model NAME switches."
    ) in said(ui)


def test_images_past_half_the_budget_are_refused(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    settings.context_budget = 6000
    agent = agent_for(FakeModel(), settings, tmp_path)
    (tmp_path / "big.png").write_bytes(png(1920, 1080))
    pending: list[dict[str, Any]] = []
    cli.image_command("big.png", agent, SERVER, ui, pending)  # type: ignore[arg-type]
    cli.image_command("big.png", agent, SERVER, ui, pending)  # type: ignore[arg-type]
    assert len(pending) == 1
    assert "about 4,084 tokens, more than half of the 6,000" in said(ui)


def test_images_read_apart_are_measured_against_the_window(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    # Qwen3.5-4B-NPU reads each image in a request of its own, and sends only
    # what it read in the conversation: the prompt limit, which the
    # conversation is kept under, is not the images' (#380).
    settings.model = "Qwen3.5-4B-NPU"
    agent = agent_for(FakeModel(), settings, tmp_path)
    agent.context_tokens, agent.prompt_limit = 20416, 4096
    assert agent.limit_budget is not None
    (tmp_path / "shot.png").write_bytes(png(1920, 1080))
    pending: list[dict[str, Any]] = []
    cli.image_command("shot.png", agent, SERVER, ui, pending)  # type: ignore[arg-type]
    assert len(pending) == 1
    assert agent.limit_budget // 2 < pending[0]["tokens"] <= agent.window_budget // 2
    # A model that reads them in the conversation measures them against it.
    settings.model = "Qwen3-4B-Instruct-2507-NPU"
    again: list[dict[str, Any]] = []
    cli.image_command("shot.png", agent, SERVER, ui, again)  # type: ignore[arg-type]
    assert again == []
    assert f"more than half of the {agent.limit_budget:,}" in said(ui)


def test_an_image_named_two_ways_is_attached_once(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "shot.png").write_bytes(png(40, 30))
    agent = agent_for(FakeModel(), settings, work)
    pending: list[dict[str, Any]] = []
    cli.image_command("../shot.png", agent, SERVER, ui, pending)  # type: ignore[arg-type]
    cli.attach_named("what's wrong in ../shot.png?", agent, SERVER, ui, pending)  # type: ignore[arg-type]
    cli.attach_named(f"or {tmp_path}/shot.png?", agent, SERVER, ui, pending)  # type: ignore[arg-type]
    assert [image["path"] for image in pending] == [
        str((tmp_path / "shot.png").resolve())
    ]


def test_a_dragged_path_is_attached_and_one_that_cannot_be_still_sends(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    agent = agent_for(FakeModel(), settings, tmp_path)
    (tmp_path / "my photo.png").write_bytes(png(40, 30))
    (tmp_path / "fake.png").write_text("text")
    pending: list[dict[str, Any]] = []
    text = f"what is in '{tmp_path / 'my photo.png'}' and fake.png?"
    cli.attach_named(text, agent, SERVER, ui, pending)  # type: ignore[arg-type]
    assert [image["name"] for image in pending] == ["my photo.png"]
    assert "fake.png is not an image Hearth can attach" in said(ui)
    assert "The message goes without it." in said(ui)


def test_the_repl_sends_an_attached_image_with_the_next_message(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through Lemonade's client, as OpenAI-style parts."""
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    asked: list[Any] = []
    client = LemonadeClient(
        "http://lemonade.test/v1", transport=fake_lemonade(asked=asked)
    )
    agent = Agent(
        client=client,
        settings=settings,
        policy=PermissionPolicy("ask"),
        cwd=tmp_path,
        ui=ui,
    )
    (tmp_path / "chart.png").write_bytes(png(40, 30))
    lines = iter(["/image chart.png", "/help", "what is this?", "and now?", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert cli.repl(agent, client, ui) == 0
    first, second = asked
    assert first[0]["type"] == "image_url" and first[1]["text"].endswith(
        "what is this?"
    )
    assert second == "and now?", "only the message after /image has it"
    assert "attached" not in agent.messages[-2]


def test_a_file_dropped_on_the_prompt_is_a_message_not_a_command(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Terminals drop an absolute path unquoted, so the line begins with /."""
    ui = cli.TerminalUI(out=io.StringIO(), color=False)
    asked: list[Any] = []
    client = LemonadeClient(
        "http://lemonade.test/v1", transport=fake_lemonade(asked=asked)
    )
    agent = Agent(
        client=client,
        settings=settings,
        policy=PermissionPolicy("ask"),
        cwd=tmp_path,
        ui=ui,
    )
    (tmp_path / "chart.png").write_bytes(png(40, 30))
    (tmp_path / "my chart.png").write_bytes(png(40, 30))
    chart = str(tmp_path / "chart.png")
    spaced = str(tmp_path / "my chart.png").replace(" ", "\\ ")
    lines = iter([chart, f"{spaced} what is this?", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert cli.repl(agent, client, ui) == 0
    assert "Unknown command" not in said(ui)
    first, second = asked
    assert first[0]["type"] == "image_url" and first[1]["text"].endswith(chart)
    assert second[0]["type"] == "image_url"
    assert second[1]["text"].endswith("what is this?")


def test_only_a_path_with_a_second_slash_is_taken_for_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "chart.png").write_bytes(png(40, 30))
    chart, gone = (
        (tmp_path / "chart.png").as_posix(),
        (tmp_path / "gone.png").as_posix(),
    )
    assert images.starts_with_a_file(f"{chart} and?", tmp_path)
    assert not images.starts_with_a_file(gone, tmp_path)
    assert not images.starts_with_a_file("/help", tmp_path)
    # Even where a file of a command's name sits at the root, as /init on WSL.
    monkeypatch.setattr(images, "_a_file", lambda word, cwd, wsl: Path(word))
    assert not images.starts_with_a_file("/init", tmp_path)
    assert images.starts_with_a_file("/home/me/a.png", tmp_path)


def test_main_one_shot_attaches_an_image_named_in_the_prompt(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in [
        "HEARTH_BASE_URL",
        "LEMONADE_BASE_URL",
        "HEARTH_MODEL",
        "HEARTH_BACKEND",
    ]:
        monkeypatch.delenv(name, raising=False)
    # Its own home: never the real mcp.json, and the servers in it.
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path / "home"))
    asked: list[Any] = []
    lemonade = fake_lemonade(asked=asked)
    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=lemonade),
    )
    monkeypatch.setattr(cli, "reads_images", lambda client, model: None)
    (tmp_path / "chart.png").write_bytes(png(40, 30))
    assert cli.main(["-p", "what is in chart.png?", "--cwd", str(tmp_path)]) == 0
    assert "Attached chart.png" in capsys.readouterr().out
    assert asked[0][0]["type"] == "image_url"
