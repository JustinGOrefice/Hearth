"""Tests for Hearth's copy of a GGUF model's chat template (#349)."""

import io
import json
import shlex
import struct
from pathlib import Path
from typing import Any

import httpx
import pytest

from hearth.chat_templates import (
    KEPT_LINE,
    STOCK_LINE,
    checkpoint_file,
    failed_mark,
    gguf_chat_template,
    hub_folder,
    keep_empty_thinking,
    write_copy,
)
from hearth.llm import LemonadeClient

# The part of Qwen3.5's template that writes a reply, as its GGUF files have it.
QWEN35 = r"""{%- for message in messages %}
    {%- if message.role == "assistant" %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
    {%- endif %}
{%- endfor %}"""


def gguf(path: Path, template: str | None, version: int = 3) -> Path:
    """A GGUF header with keys of several types before the template, as the
    real files have the tokenizer's long arrays first."""

    def string(text: str) -> bytes:
        data = text.encode("utf-8")
        return struct.pack("<Q", len(data)) + data

    keys = [
        string("general.architecture") + struct.pack("<I", 8) + string("qwen35"),
        string("general.alignment") + struct.pack("<II", 4, 32),
        string("tokenizer.ggml.tokens")
        + struct.pack("<IIQ", 9, 8, 2) + string("a") + string("bb"),
        string("tokenizer.ggml.scores")
        + struct.pack("<IIQ", 9, 6, 2) + struct.pack("<ff", 0.5, 1.5),
        string("x.nested")
        + struct.pack("<IIQ", 9, 9, 1) + struct.pack("<IQ", 8, 1) + string("z"),
    ]  # fmt: skip
    if template is not None:
        keys.append(
            string("tokenizer.chat_template") + struct.pack("<I", 8) + string(template)
        )
    path.write_bytes(
        b"GGUF" + struct.pack("<IQQ", version, 0, len(keys)) + b"".join(keys)
    )
    return path


def test_the_copy_keeps_the_empty_block_and_changes_nothing_else() -> None:
    copy = keep_empty_thinking(QWEN35)
    assert copy == QWEN35.replace(STOCK_LINE, KEPT_LINE)
    changed = [
        (a, b)
        for a, b in zip(QWEN35.splitlines(), copy.splitlines(), strict=True)
        if a != b
    ]
    assert changed == [(f"        {STOCK_LINE}", f"        {KEPT_LINE}")]


@pytest.mark.parametrize(
    "template",
    [
        "{{- messages[0].content }}",  # another model's
        QWEN35 + "\n" + QWEN35,  # the line twice: not the one Hearth knows
        QWEN35.replace("'\\n<think>\\n' + reasoning_content", "reasoning_content"),
    ],
)
def test_a_template_hearth_does_not_know_gets_no_copy(template: str) -> None:
    assert keep_empty_thinking(template) is None


def test_the_template_is_read_from_the_gguf_header(tmp_path: Path) -> None:
    assert gguf_chat_template(gguf(tmp_path / "m.gguf", QWEN35)) == QWEN35
    assert gguf_chat_template(gguf(tmp_path / "v2.gguf", "x", version=2)) == "x"


def test_a_file_without_a_readable_template_gives_none(tmp_path: Path) -> None:
    assert gguf_chat_template(gguf(tmp_path / "none.gguf", None)) is None
    assert gguf_chat_template(gguf(tmp_path / "old.gguf", QWEN35, version=1)) is None
    whole = gguf(tmp_path / "cut.gguf", QWEN35).read_bytes()
    (tmp_path / "cut.gguf").write_bytes(whole[:-10])
    assert gguf_chat_template(tmp_path / "cut.gguf") is None
    (tmp_path / "text.gguf").write_text("not a model")
    assert gguf_chat_template(tmp_path / "text.gguf") is None
    assert gguf_chat_template(tmp_path / "missing.gguf") is None


def test_the_copy_is_named_by_its_contents_and_kept_byte_for_byte(
    tmp_path: Path,
) -> None:
    first = write_copy("a\nb\n", tmp_path / "templates")
    assert first.read_bytes() == b"a\nb\n"  # no \r\n on Windows
    assert write_copy("a\nb\n", tmp_path / "templates") == first
    other = write_copy("c", tmp_path / "templates")
    assert other != first and other.read_text() == "c"
    assert sorted(p.name for p in first.parent.iterdir()) == sorted(
        [first.name, other.name]
    )


def test_the_copys_path_is_whole_for_llama_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # llama-server runs in its own folder: a relative path would not be found.
    monkeypatch.chdir(tmp_path)
    copy = write_copy("a", Path(".hearth") / "chat-templates")
    assert copy.is_absolute()
    assert copy.parent == (tmp_path / ".hearth" / "chat-templates").resolve()


def test_a_checkpoint_is_found_where_hugging_face_keeps_it(tmp_path: Path) -> None:
    repo = tmp_path / "models--unsloth--Qwen3.5-9B-GGUF"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("abc123\n")
    for revision in ("abc123", "old456"):
        (repo / "snapshots" / revision).mkdir(parents=True)
        (repo / "snapshots" / revision / "Qwen3.5-9B-UD-Q4_K_XL.gguf").write_bytes(
            b"GGUF"
        )
    name = "unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-UD-Q4_K_XL.gguf"
    found = checkpoint_file(name, tmp_path)
    assert found == repo / "snapshots" / "abc123" / "Qwen3.5-9B-UD-Q4_K_XL.gguf"
    assert checkpoint_file("unsloth/Qwen3.5-9B-GGUF:other.gguf", tmp_path) is None
    assert checkpoint_file("nomic-ai/nomic-embed-text-v1-GGUF:Q4_K_S", tmp_path) is None
    assert checkpoint_file("unsloth/Qwen3.5-9B-GGUF:..\\x.gguf", tmp_path) is None
    assert checkpoint_file("unsloth/Qwen3.5-4B-GGUF:Qwen3.5-4B.gguf", tmp_path) is None
    assert checkpoint_file("no-org:m.gguf", tmp_path) is None


def test_a_checkpoint_named_by_its_variant_finds_its_one_file(tmp_path: Path) -> None:
    def repo(name: str, *files: str) -> Path:
        snapshot = tmp_path / f"models--unsloth--{name}" / "snapshots" / "r1"
        (snapshot.parent.parent / "refs").mkdir(parents=True)
        (snapshot.parent.parent / "refs" / "main").write_text("r1")
        for file in files:
            (snapshot / file).parent.mkdir(parents=True, exist_ok=True)
            (snapshot / file).write_bytes(b"GGUF")
        return snapshot

    one = repo("A-GGUF", "A-UD-Q4_K_XL.gguf", "A-Q8_0.gguf", "mmproj-UD-Q4_K_XL.gguf")
    assert (
        checkpoint_file("unsloth/A-GGUF:UD-Q4_K_XL", tmp_path)
        == one / "A-UD-Q4_K_XL.gguf"
    )
    # A file in parts: the first holds the template.
    parts = repo(
        "B-GGUF", *(f"UD-Q4_K_XL/B-UD-Q4_K_XL-0000{i}-of-00003.gguf" for i in (1, 2, 3))
    )
    found = checkpoint_file("unsloth/B-GGUF:UD-Q4_K_XL", tmp_path)
    assert found == parts / "UD-Q4_K_XL" / "B-UD-Q4_K_XL-00001-of-00003.gguf"
    # Two files hold the variant's name: Hearth can't tell which Lemonade runs.
    repo("C-GGUF", "C-Q4_K_M.gguf", "C-Q4_K_S.gguf")
    assert checkpoint_file("unsloth/C-GGUF:Q4_K", tmp_path) is None
    assert checkpoint_file("unsloth/A-GGUF:Q2_K", tmp_path) is None
    assert checkpoint_file("unsloth/A-GGUF:", tmp_path) is None  # fmt: skip


def test_the_hub_folder_follows_hugging_faces_variables(tmp_path: Path) -> None:
    assert hub_folder({"HF_HUB_CACHE": str(tmp_path / "hub")}) == tmp_path / "hub"
    assert hub_folder({"HF_HOME": str(tmp_path)}) == tmp_path / "hub"
    assert hub_folder({}) == Path.home() / ".cache" / "huggingface" / "hub"


# -- the Lemonade client ---------------------------------------------------------------

LOCAL = "http://localhost:13305/api/v1"
ARGS = "--cache-ram 0 --chat-template-kwargs '{\"preserve_thinking\":true}' --temp 1.0 --parallel 1"
GGUF = "Qwen3.5-9B-GGUF"


def as_lemonade_keeps(args: str) -> str:
    """llamacpp_args as Lemonade's /health gives them back: each flag with its
    value, sorted by flag, and --parallel last; quoted values as sent."""
    words = shlex.split(args, posix=False)
    pairs: list[tuple[str, ...]] = []
    for word in words:
        if word.startswith("--") or not pairs:
            pairs.append((word,))
        else:
            pairs[-1] = (*pairs[-1], word)
    pairs.sort(key=lambda pair: (pair[0] == "--parallel", pair[0]))
    return " ".join(" ".join(pair) for pair in pairs)


class FakeLemonade:
    """Enough of Lemonade for a GGUF model's load and chats.

    recipes maps each model to its recipe; options is what
    /models/{model}/options answers (None: a Lemonade without it), failing
    with a 500 the first options_errors times. loaded maps a loaded model to
    its recipe_options.
    """

    def __init__(self, recipes: dict[str, str], options: dict[str, Any] | None) -> None:
        self.recipes = recipes
        self.options = options
        self.options_errors = 0
        self.downloaded = True
        self.loaded: dict[str, dict[str, Any]] = {}
        self.loads: list[dict[str, Any]] = []
        self.chats: list[dict[str, Any]] = []
        self.refuse_args = False
        self.refuse_all = False
        self.time_out_args = False
        self.asked: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/v1")
        self.asked.append(f"{request.method} {path}")
        if path == "/health":
            running = [
                {"model_name": name, "recipe_options": options}
                for name, options in self.loaded.items()
            ]
            return httpx.Response(200, json={"all_models_loaded": running})
        if path.endswith("/options"):
            name = path.split("/")[2]
            if self.options_errors:
                self.options_errors -= 1
                return httpx.Response(500, json={"error": "busy"})
            if self.options is None or name not in self.recipes:
                return httpx.Response(404, json={"error": "not found"})
            return httpx.Response(
                200, json={"recipe": self.recipes[name], **self.options}
            )
        if path.startswith("/models/"):
            name = path.split("/")[2]
            if name not in self.recipes:
                return httpx.Response(404, json={"error": "not found"})
            main = f"unsloth/{name}:{name}.gguf"
            return httpx.Response(200, json={
                "recipe": self.recipes[name], "downloaded": self.downloaded,
                "checkpoints": {"main": main},
            })  # fmt: skip
        if path == "/load":
            body = json.loads(request.content)
            if self.time_out_args and "llamacpp_args" in body:
                raise httpx.ReadTimeout("timed out", request=request)
            if self.refuse_all or (self.refuse_args and "llamacpp_args" in body):
                return httpx.Response(500, json={"error": "llama-server exited"})
            self.loads.append(body)
            options: dict[str, Any] = {"ctx_size": body["ctx_size"]}
            if "llamacpp_args" in body:
                options["llamacpp_args"] = as_lemonade_keeps(body["llamacpp_args"])
            self.loaded = {body["model_name"]: options}
            return httpx.Response(200, json={"status": "success"})
        if path == "/chat/completions":
            self.chats.append(json.loads(request.content))
            chunk = {"choices": [{"index": 0, "delta": {"content": "OK"}}]}
            return httpx.Response(
                200, content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
            )
        return httpx.Response(404)

    def client(self, url: str = LOCAL, templates: Path | None = None) -> LemonadeClient:
        client = LemonadeClient(url, transport=httpx.MockTransport(self.handler))
        client.template_dir = templates
        return client


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Hugging Face's cache, holding Qwen3.5-9B-GGUF's file with QWEN35."""
    hub = tmp_path / "hub"
    repo = hub / "models--unsloth--Qwen3.5-9B-GGUF"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("abc123")
    (repo / "snapshots" / "abc123").mkdir(parents=True)
    gguf(repo / "snapshots" / "abc123" / "Qwen3.5-9B-GGUF.gguf", QWEN35)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    return hub


def lemonade() -> FakeLemonade:
    return FakeLemonade(
        {GGUF: "llamacpp", "Qwen3.5-4B-NPU": "ryzenai-llm"},
        {"effective": {"llamacpp_args": ARGS, "ctx_size": -1}},
    )


def test_a_gguf_model_loads_with_hearths_copy_of_its_template(
    hub: Path, tmp_path: Path
) -> None:
    server = lemonade()
    client = server.client(templates=tmp_path / "templates")
    client.load(GGUF, 20422)
    [copy] = (tmp_path / "templates").iterdir()
    assert copy.read_text(encoding="utf-8") == keep_empty_thinking(QWEN35)
    # Lemonade's own arguments for the model go too: a load's replace them.
    assert server.loads == [{
        "model_name": GGUF,
        "ctx_size": 20422,
        "llamacpp_args": f"{ARGS} --chat-template-file {copy.as_posix()}",
    }]  # fmt: skip
    # Lemonade keeps them in its own order.
    kept = server.loaded[GGUF]["llamacpp_args"]
    assert kept.startswith("--cache-ram 0 --chat-template-file ")
    assert kept.endswith(" --parallel 1")
    assert client.loaded_as_hearth_loads(GGUF)

    # Loaded by something else, without the copy, it is to be loaded again.
    server.loaded = {GGUF: {"ctx_size": 20422, "llamacpp_args": ARGS}}
    assert not client.loaded_as_hearth_loads(GGUF)
    server.loaded = {GGUF: {"ctx_size": 20422}}
    assert not client.loaded_as_hearth_loads(GGUF)
    # Loaded with a template someone chose, it is theirs.
    theirs = f"{ARGS} --chat-template-file C:/mine/qwen.jinja"
    server.loaded = {GGUF: {"ctx_size": 20422, "llamacpp_args": theirs}}
    assert client.loaded_as_hearth_loads(GGUF)
    server.loaded = {}
    assert client.loaded_as_hearth_loads(GGUF)  # not loaded: the window says


def test_hearth_makes_its_copies_in_its_own_folder(tmp_path: Path) -> None:
    from hearth import cli
    from hearth.config import Settings

    settings = Settings(home=tmp_path)
    client = cli.make_client("lemonade", LOCAL, settings)
    assert isinstance(client, LemonadeClient)
    assert client.template_dir == tmp_path / "chat-templates"


def test_the_npu_models_load_as_before(hub: Path, tmp_path: Path) -> None:
    # Even with a file the template could be read from: its recipe says no.
    snapshot = hub / "models--unsloth--Qwen3.5-4B-NPU" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot.parent.parent / "refs").mkdir()
    (snapshot.parent.parent / "refs" / "main").write_text("abc123")
    gguf(snapshot / "Qwen3.5-4B-NPU.gguf", QWEN35)
    server = lemonade()
    client = server.client(templates=tmp_path / "templates")
    client.load("Qwen3.5-4B-NPU", 20422)
    assert server.loads == [{"model_name": "Qwen3.5-4B-NPU", "ctx_size": 20422}]
    assert client.loaded_as_hearth_loads("Qwen3.5-4B-NPU")
    assert not (tmp_path / "templates").exists()


@pytest.mark.parametrize(
    "case",
    [
        "remote",
        "no folder",
        "older lemonade",
        "template chosen",
        "unknown template",
        "no file",
        "not downloaded",
    ],
)
def test_no_copy_without_everything_it_needs(
    case: str, hub: Path, tmp_path: Path
) -> None:
    server = lemonade()
    url, templates = LOCAL, tmp_path / "templates"
    if case == "remote":  # llama-server could not read the copy from this disk
        url = "http://192.168.1.20:13305/api/v1"
    elif case == "no folder":
        templates = None
    elif case == "older lemonade":  # no /options: a load would drop its arguments
        server.options = None
    elif case == "template chosen":  # the user's own template stays
        server.options = {
            "effective": {"llamacpp_args": ARGS + " --chat-template chatml"}
        }
    elif case == "unknown template":
        gguf(next(hub.rglob("*.gguf")), "{{- messages[0].content }}")
    elif case == "no file":
        next(hub.rglob("*.gguf")).unlink()
    elif case == "not downloaded":  # its arguments lack the architecture's
        server.downloaded = False
    client = server.client(url, templates)
    client.load(GGUF, 20422)
    assert server.loads == [{"model_name": GGUF, "ctx_size": 20422}]
    assert client.loaded_as_hearth_loads(GGUF)


def test_a_load_that_fails_with_the_copy_is_done_without_it(
    hub: Path, tmp_path: Path
) -> None:
    server = lemonade()
    server.refuse_args = True
    templates = tmp_path / "templates"
    client = server.client(templates=templates)
    client.load(GGUF, 20422)
    assert server.loads == [{"model_name": GGUF, "ctx_size": 20422}]
    [copy] = templates.glob("*.jinja")
    mark = failed_mark(copy)
    assert "llama-server exited" in mark.read_text(encoding="utf-8")
    # Not tried again, and the model is not loaded again for it: in this run,
    assert client.loaded_as_hearth_loads(GGUF)
    client.load(GGUF, 20422)
    assert server.asked.count("POST /load") == 3
    # nor in the next.
    again = server.client(templates=templates)
    assert again.loaded_as_hearth_loads(GGUF)
    again.load(GGUF, 20422)
    assert server.asked.count("POST /load") == 4
    assert server.loads == [{"model_name": GGUF, "ctx_size": 20422}] * 3
    # Deleting the mark tries the copy again.
    mark.unlink()
    server.refuse_args = False
    server.client(templates=templates).load(GGUF, 20422)
    assert "llamacpp_args" in server.loads[-1]


def test_a_load_that_fails_either_way_keeps_the_copy(hub: Path, tmp_path: Path) -> None:
    from hearth.llm import ServerError

    server = lemonade()
    server.refuse_all = True  # such as too little memory: not the copy's fault
    client = server.client(templates=tmp_path / "templates")
    with pytest.raises(ServerError):
        client.load(GGUF, 20422)
    assert not list((tmp_path / "templates").glob("*.failed"))
    server.refuse_all = False
    client.load(GGUF, 20422)
    assert "llamacpp_args" in server.loads[-1]


def test_a_load_with_the_copy_that_gets_no_answer_fails_as_any_load(
    hub: Path, tmp_path: Path
) -> None:
    from hearth.llm import ServerError

    # A big model's load that runs past the timeout, or a dropped connection:
    # Lemonade said nothing against the copy, so it stays.
    server = lemonade()
    server.time_out_args = True
    client = server.client(templates=tmp_path / "templates")
    with pytest.raises(ServerError):
        client.load(GGUF, 20422)
    assert server.asked.count("POST /load") == 1  # no load without the copy
    assert not list((tmp_path / "templates").glob("*.failed"))
    server.time_out_args = False
    client.load(GGUF, 20422)
    assert "llamacpp_args" in server.loads[-1]


def test_a_server_error_on_the_way_is_asked_again(hub: Path, tmp_path: Path) -> None:
    server = lemonade()
    server.options_errors = 1
    client = server.client(templates=tmp_path / "templates")
    client.load(GGUF, 20422)
    client.load(GGUF, 30000)
    assert ["llamacpp_args" in body for body in server.loads] == [False, True]
    # A Lemonade without /options is not asked again.
    server.options = None
    older = server.client(templates=tmp_path / "older")
    older.load(GGUF, 20422)
    older.load(GGUF, 30000)
    # Asked twice above, for the 500 and then the answer, and once here.
    assert server.asked.count(f"GET /models/{GGUF}/options") == 3


def test_a_folder_with_a_space_is_quoted(hub: Path, tmp_path: Path) -> None:
    server = lemonade()
    client = server.client(templates=tmp_path / "Jo Smith" / "templates")
    client.load(GGUF, 20422)
    [copy] = (tmp_path / "Jo Smith" / "templates").iterdir()
    assert server.loads[0]["llamacpp_args"].endswith(
        f" --chat-template-file '{copy.as_posix()}'"
    )
    assert client.loaded_as_hearth_loads(GGUF)


def test_thinking_off_goes_with_the_copy_as_the_templates_setting(
    hub: Path, tmp_path: Path
) -> None:
    server = lemonade()
    client = server.client(templates=tmp_path / "templates")
    client.chat([{"role": "user", "content": "hi"}], model=GGUF,
                options={"enable_thinking": False})  # fmt: skip
    # An editor's request through hearth serve may say "thinking", and may
    # carry other settings for the template.
    client.chat([{"role": "user", "content": "hi"}], model=GGUF,
                options={"thinking": False, "chat_template_kwargs": {"x": 1}})  # fmt: skip
    client.chat([{"role": "user", "content": "hi"}], model=GGUF)
    first, second, on = server.chats
    assert "enable_thinking" not in first
    assert first["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking" not in second
    assert second["chat_template_kwargs"] == {"x": 1, "enable_thinking": False}
    assert "chat_template_kwargs" not in on and "enable_thinking" not in on
    assert server.asked.count(f"GET /models/{GGUF}") == 1  # asked once


@pytest.mark.parametrize("model", ["Qwen3.5-4B-NPU", GGUF, "unknown"])
def test_without_the_copy_thinking_goes_off_as_before(
    model: str, hub: Path, tmp_path: Path
) -> None:
    # The NPU models ignore chat_template_kwargs: with tools, Qwen3.5-4B-NPU
    # then thinks as long as with no switch at all. A GGUF model without the
    # copy gains nothing by it, and it was measured only with the copy (#349).
    server = lemonade()
    if model == GGUF:
        gguf(next(hub.rglob("*.gguf")), "{{- messages[0].content }}")
    client = server.client(templates=tmp_path / "templates")
    for _ in range(2):
        client.chat([{"role": "user", "content": "hi"}], model=model,
                    options={"enable_thinking": False})  # fmt: skip
    for body in server.chats:
        assert body["enable_thinking"] is False and "chat_template_kwargs" not in body
    # A model Lemonade says nothing about is asked about again next time.
    assert server.asked.count(f"GET /models/{model}") == (
        2 if model == "unknown" else 1
    )


# -- loading as Hearth does --------------------------------------------------------------


class Loaded:
    """A client with model loaded with window tokens, and maybe without
    Hearth's template."""

    name = "Lemonade"

    def __init__(self, window: int, as_hearth_loads: bool) -> None:
        self.window = window
        self.as_hearth_loads = as_hearth_loads
        self.loads: list[tuple[str, int]] = []

    def loaded_models(self) -> list[str]:
        return ["m"]

    def loaded_window(self, model: str) -> int:
        return self.window

    def loaded_as_hearth_loads(self, model: str) -> bool:
        return self.as_hearth_loads

    def load(self, model: str, ctx_size: int) -> None:
        self.loads.append((model, ctx_size))

    def chat(self, *args: Any, **kwargs: Any) -> None:
        pass


def test_serve_loads_a_gguf_model_with_the_copy(
    hub: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hearth import cli
    from hearth.agent import context_window
    from hearth.config import Settings
    from hearth.serve import ProxyServer

    monkeypatch.setattr(ProxyServer, "serve_forever", lambda self: None)
    server = lemonade()

    def serve() -> None:
        settings = Settings(
            model=GGUF, base_url=LOCAL, backend="lemonade", home=tmp_path / "home"
        )
        ui = cli.TerminalUI(out=io.StringIO(), color=False)
        transport = httpx.MockTransport(server.handler)
        code = cli.serve(settings, ui, "127.0.0.1", 0, transport, cwd=tmp_path)
        assert code == 0

    serve()
    [copy] = (tmp_path / "home" / "chat-templates").iterdir()
    args = server.loads[0]["llamacpp_args"]  # quoted, if the path has a space
    assert args.startswith(f"{ARGS} --chat-template-file ")
    assert copy.as_posix() in args
    first = {
        "model_name": GGUF,
        "ctx_size": context_window(Settings()),
        "llamacpp_args": args,
    }
    assert server.loads == [first]
    serve()  # loaded as it should be, it is left alone
    assert server.loads == [first]
    # Loaded by another program, without the copy and with a bigger window.
    server.loaded = {GGUF: {"ctx_size": 40000, "llamacpp_args": ARGS}}
    serve()
    assert server.loads == [first, {**first, "ctx_size": 40000}]


@pytest.mark.parametrize("load", ["hearth", "bench"])
def test_a_model_without_hearths_template_is_loaded_again_with_its_window(
    load: str, tmp_path: Path
) -> None:
    from hearth import cli
    from hearth.agent import context_window
    from hearth.bench.run import warm_up
    from hearth.config import Settings

    settings = Settings(model="m", home=tmp_path)
    needed = context_window(settings)

    def run(client: Loaded) -> None:
        if load == "hearth":
            cli.load_model(client, settings, cli.TerminalUI(out=io.StringIO()))  # type: ignore[arg-type]
        else:
            warm_up(client, "m", needed)  # type: ignore[arg-type]

    as_loaded = Loaded(needed + 5000, as_hearth_loads=True)
    run(as_loaded)
    assert as_loaded.loads == []
    # The bigger window it had is kept.
    without = Loaded(needed + 5000, as_hearth_loads=False)
    run(without)
    assert without.loads == [("m", needed + 5000)]
    small = Loaded(needed - 1, as_hearth_loads=True)
    run(small)
    assert small.loads == [("m", needed)]
