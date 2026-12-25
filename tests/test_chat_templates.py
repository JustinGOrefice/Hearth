"""Tests for Hearth's copy of a GGUF model's chat template (#349)."""

import io
import json
import struct
from pathlib import Path
from typing import Any

import httpx
import pytest

from hearth.chat_templates import (
    KEPT_LINE,
    STOCK_LINE,
    checkpoint_file,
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
    assert checkpoint_file("unsloth/Qwen3.5-4B-GGUF:Qwen3.5-4B.gguf", tmp_path) is None
    assert checkpoint_file("no-org:m.gguf", tmp_path) is None


def test_the_hub_folder_follows_hugging_faces_variables(tmp_path: Path) -> None:
    assert hub_folder({"HF_HUB_CACHE": str(tmp_path / "hub")}) == tmp_path / "hub"
    assert hub_folder({"HF_HOME": str(tmp_path)}) == tmp_path / "hub"
    assert hub_folder({}) == Path.home() / ".cache" / "huggingface" / "hub"


# -- the Lemonade client ---------------------------------------------------------------

LOCAL = "http://localhost:13305/api/v1"
ARGS = "--cache-ram 0 --chat-template-kwargs '{\"preserve_thinking\":true}' --temp 1.0 --parallel 1"


class FakeLemonade:
    """Enough of Lemonade for a GGUF model's load and chats.

    recipes maps each model to its recipe; options is what
    /models/{model}/options answers (None: a Lemonade without it). loaded maps
    a loaded model to its recipe_options, and command to its launch_command.
    """

    def __init__(self, recipes: dict[str, str], options: dict[str, Any] | None) -> None:
        self.recipes = recipes
        self.options = options
        self.loaded: dict[str, dict[str, Any]] = {}
        self.command: list[str] | None = None
        self.loads: list[dict[str, Any]] = []
        self.chats: list[dict[str, Any]] = []
        self.refuse_args = False
        self.asked: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/v1")
        self.asked.append(f"{request.method} {path}")
        if path == "/health":
            running = [
                {"model_name": name, "recipe_options": options,
                 **({"launch_command": self.command} if self.command else {})}
                for name, options in self.loaded.items()
            ]  # fmt: skip
            return httpx.Response(200, json={"all_models_loaded": running})
        if path.endswith("/options"):
            name = path.split("/")[2]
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
            return httpx.Response(
                200, json={"recipe": self.recipes[name], "checkpoints": {"main": main}}
            )
        if path == "/load":
            body = json.loads(request.content)
            if self.refuse_args and "llamacpp_args" in body:
                return httpx.Response(500, json={"error": "llama-server exited"})
            self.loads.append(body)
            self.loaded = {body["model_name"]: {"ctx_size": body["ctx_size"],
                           **({"llamacpp_args": body["llamacpp_args"]} if "llamacpp_args" in body else {})}}  # fmt: skip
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
        {"Qwen3.5-9B-GGUF": "llamacpp", "Qwen3.5-4B-NPU": "ryzenai-llm"},
        {"effective": {"llamacpp_args": ARGS, "ctx_size": -1}},
    )


def test_a_gguf_model_loads_with_hearths_copy_of_its_template(
    hub: Path, tmp_path: Path
) -> None:
    server = lemonade()
    client = server.client(templates=tmp_path / "templates")
    client.load("Qwen3.5-9B-GGUF", 20422)
    [copy] = (tmp_path / "templates").iterdir()
    assert copy.read_text(encoding="utf-8") == keep_empty_thinking(QWEN35)
    # Lemonade's own arguments for the model go too: a load's replace them.
    assert server.loads == [{
        "model_name": "Qwen3.5-9B-GGUF",
        "ctx_size": 20422,
        "llamacpp_args": f"{ARGS} --chat-template-file {copy.as_posix()}",
    }]  # fmt: skip
    assert client.loaded_as_hearth_loads("Qwen3.5-9B-GGUF")

    # Loaded by something else, without the copy, it is to be loaded again.
    server.loaded = {"Qwen3.5-9B-GGUF": {"ctx_size": 20422, "llamacpp_args": ARGS}}
    assert not client.loaded_as_hearth_loads("Qwen3.5-9B-GGUF")
    server.loaded = {}
    assert client.loaded_as_hearth_loads(
        "Qwen3.5-9B-GGUF"
    )  # not loaded: the window says


def test_the_npu_models_load_as_before(hub: Path, tmp_path: Path) -> None:
    server = lemonade()
    client = server.client(templates=tmp_path / "templates")
    client.load("Qwen3.5-4B-NPU", 20422)
    assert server.loads == [{"model_name": "Qwen3.5-4B-NPU", "ctx_size": 20422}]
    assert client.loaded_as_hearth_loads("Qwen3.5-4B-NPU")
    assert not (tmp_path / "templates").exists()


def test_the_template_comes_from_the_file_llama_server_runs(tmp_path: Path) -> None:
    # Loaded already, the model's file is the one in its launch command, even
    # outside Hugging Face's cache.
    server = lemonade()
    model = gguf(tmp_path / "elsewhere.gguf", QWEN35)
    server.loaded = {"Qwen3.5-9B-GGUF": {"ctx_size": 20422, "llamacpp_args": ARGS}}
    server.command = ["llama-server", "-m", str(model), "--port", "8001"]
    client = server.client(templates=tmp_path / "templates")
    assert not client.loaded_as_hearth_loads("Qwen3.5-9B-GGUF")
    client.load("Qwen3.5-9B-GGUF", 20422)
    assert "--chat-template-file" in server.loads[0]["llamacpp_args"]


@pytest.mark.parametrize(
    "case",
    [
        "remote",
        "no folder",
        "older lemonade",
        "template chosen",
        "unknown template",
        "no file",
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
    client = server.client(url, templates)
    client.load("Qwen3.5-9B-GGUF", 20422)
    assert server.loads == [{"model_name": "Qwen3.5-9B-GGUF", "ctx_size": 20422}]
    assert client.loaded_as_hearth_loads("Qwen3.5-9B-GGUF")


def test_a_load_that_fails_with_the_copy_is_done_without_it(
    hub: Path, tmp_path: Path
) -> None:
    server = lemonade()
    server.refuse_args = True
    client = server.client(templates=tmp_path / "templates")
    client.load("Qwen3.5-9B-GGUF", 20422)
    assert server.loads == [{"model_name": "Qwen3.5-9B-GGUF", "ctx_size": 20422}]
    # Not tried again in this run, and the model is not loaded again for it.
    assert client.loaded_as_hearth_loads("Qwen3.5-9B-GGUF")
    client.load("Qwen3.5-9B-GGUF", 20422)
    # The first load tried the copy once, then went without; the second went
    # straight without.
    assert server.asked.count("POST /load") == 3
    assert server.loads == [{"model_name": "Qwen3.5-9B-GGUF", "ctx_size": 20422}] * 2


def test_a_folder_with_a_space_is_quoted(hub: Path, tmp_path: Path) -> None:
    server = lemonade()
    client = server.client(templates=tmp_path / "Jo Smith" / "templates")
    client.load("Qwen3.5-9B-GGUF", 20422)
    [copy] = (tmp_path / "Jo Smith" / "templates").iterdir()
    assert server.loads[0]["llamacpp_args"].endswith(
        f" --chat-template-file '{copy.as_posix()}'"
    )
    assert client.loaded_as_hearth_loads("Qwen3.5-9B-GGUF")


def test_thinking_off_goes_to_a_gguf_model_as_the_templates_setting() -> None:
    server = lemonade()
    client = server.client()
    client.chat([{"role": "user", "content": "hi"}], model="Qwen3.5-9B-GGUF",
                options={"enable_thinking": False})  # fmt: skip
    # An editor's request through hearth serve may say "thinking", and may
    # carry other settings for the template.
    client.chat([{"role": "user", "content": "hi"}], model="Qwen3.5-9B-GGUF",
                options={"thinking": False, "chat_template_kwargs": {"x": 1}})  # fmt: skip
    client.chat([{"role": "user", "content": "hi"}], model="Qwen3.5-9B-GGUF")
    first, second, on = server.chats
    assert "enable_thinking" not in first
    assert first["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking" not in second
    assert second["chat_template_kwargs"] == {"x": 1, "enable_thinking": False}
    assert "chat_template_kwargs" not in on and "enable_thinking" not in on
    assert server.asked.count("GET /models/Qwen3.5-9B-GGUF") == 1  # asked once


def test_the_npu_models_keep_lemonades_thinking_switch() -> None:
    # They ignore chat_template_kwargs: with tools, Qwen3.5-4B-NPU then thinks
    # as long as with no switch at all (#349).
    server = lemonade()
    client = server.client()
    client.chat([{"role": "user", "content": "hi"}], model="Qwen3.5-4B-NPU",
                options={"enable_thinking": False})  # fmt: skip
    # A model Lemonade says nothing about is asked about again next time.
    client.chat([{"role": "user", "content": "hi"}], model="unknown",
                options={"enable_thinking": False})  # fmt: skip
    client.chat([{"role": "user", "content": "hi"}], model="unknown",
                options={"enable_thinking": False})  # fmt: skip
    for body in server.chats:
        assert body["enable_thinking"] is False and "chat_template_kwargs" not in body
    assert server.asked.count("GET /models/unknown") == 2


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
