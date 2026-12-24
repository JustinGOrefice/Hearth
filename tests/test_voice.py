"""Voice (#168): the parts that need no audio hardware.

sounddevice, the two models and the download are stand-ins here: conftest
keeps every test off the real microphone and speakers.
"""

from __future__ import annotations

import builtins
import collections
import contextlib
import importlib.util
import io
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
import types
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from hearth import cli, voice
from hearth.config import Settings
from hearth.prompt import VOICE_SECTION, build_system_prompt

from .test_assistant_cli import at_keyboard, fake_lemonade, make_agent, output, users

np = pytest.importorskip("numpy")
audio = pytest.importorskip("hearth.audio")

# conftest puts a refusal in its place for every test: this is the real one.
LOAD_SOUNDDEVICE = voice.load_sounddevice


@pytest.fixture(autouse=True)
def not_wsl(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hints for WSL only where a test asks for them."""
    monkeypatch.setattr(voice, "is_wsl", lambda: False)


# -- stand-ins


class PortAudioError(Exception):
    pass


class CallbackStop(Exception):
    pass


class FakeInput:
    """An InputStream that gives the callback its blocks once started."""

    def __init__(
        self, sd: FakeSd, *, samplerate: float, callback: Any, **_: Any
    ) -> None:
        if samplerate not in sd.input_rates:
            raise PortAudioError("Invalid sample rate", audio.INVALID_SAMPLE_RATE)
        self.sd = sd
        self.samplerate = samplerate
        self.callback = callback

    def start(self) -> None:
        self.sd.events.append("start")
        self.sd.press("start input")
        for block in self.sd.blocks:
            self.callback(block.reshape(-1, 1), block.size, None, None)

    def stop(self) -> None:
        self.sd.events.append("stop")

    def abort(self) -> None:
        self.sd.events.append("abort")

    def close(self) -> None:
        self.sd.events.append("close")


class FakeOutput:
    """An OutputStream that takes blocks from the callback on a thread of its
    own, as a device does, and keeps what it was given."""

    def __init__(
        self,
        sd: FakeSd,
        *,
        samplerate: float,
        callback: Any,
        finished_callback: Any = None,
        **_: Any,
    ) -> None:
        if samplerate not in sd.output_rates:
            raise PortAudioError("Invalid sample rate", audio.INVALID_SAMPLE_RATE)
        self.sd = sd
        self.samplerate = samplerate
        self.callback = callback
        self.finished = finished_callback
        self.played: list[Any] = []
        self.aborted = threading.Event()
        sd.outputs.append(self)

    def start(self) -> None:
        if self.sd.output_start_error is not None:
            raise self.sd.output_start_error
        threading.Thread(target=self._run, daemon=True).start()
        self.sd.press("start output")

    def _run(self) -> None:
        while not self.aborted.is_set():
            block = np.zeros((256, 1), np.float32)
            try:
                self.callback(block, 256, None, None)
            except CallbackStop:
                self.played.append(block[:, 0].copy())
                break
            self.played.append(block[:, 0].copy())
            time.sleep(0.001)
        if self.finished:
            self.finished()

    def abort(self) -> None:
        self.sd.events.append("abort output")
        self.aborted.set()
        if self.sd.abort_error is not None:  # once, as a Ctrl-C would come
            error, self.sd.abort_error = self.sd.abort_error, None
            raise error

    def close(self) -> None:
        self.sd.events.append("close output")
        self.aborted.set()

    def sound(self) -> Any:
        return np.concatenate(self.played) if self.played else np.zeros(0)


class FakeSd:
    """The parts of sounddevice that voice uses."""

    PortAudioError = PortAudioError
    CallbackStop = CallbackStop

    def __init__(
        self,
        blocks: list[Any] | None = None,
        *,
        input_rates: tuple[float, ...] = (16_000,),
        output_rates: tuple[float, ...] = (24_000,),
        own_rate: float = 48_000,
        devices: bool = True,
    ) -> None:
        self.blocks = blocks if blocks is not None else [speech(1.0)]
        self.input_rates = input_rates
        self.output_rates = output_rates
        self.own_rate = own_rate
        self.devices = devices
        self.events: list[str] = []
        self.outputs: list[FakeOutput] = []
        # What starting or aborting the speakers raises, if anything.
        self.output_start_error: BaseException | None = None
        self.abort_error: BaseException | None = None
        # Where Ctrl-C is pressed: "open input", "start input", "open output"
        # or "start output".
        self.ctrl_c_at: str | None = None

    def press(self, at: str) -> None:
        # As PortAudio's C call returns, which is when Python acts on it.
        if self.ctrl_c_at == at:
            signal.raise_signal(signal.SIGINT)

    def InputStream(self, **settings: Any) -> FakeInput:  # noqa: N802 - as sounddevice
        if not self.devices:
            raise PortAudioError("Error querying device -1")
        stream = FakeInput(self, **settings)
        self.press("open input")
        return stream

    def OutputStream(self, **settings: Any) -> FakeOutput:  # noqa: N802 - as sounddevice
        if not self.devices:
            raise PortAudioError("Error querying device -1")
        stream = FakeOutput(self, **settings)
        self.press("open output")
        return stream

    def query_devices(self, kind: str | None = None) -> dict[str, Any]:
        if not self.devices:
            raise PortAudioError("Error querying device -1")
        name = "Microphone Array" if kind == "input" else "Speakers"
        return {"name": name, "default_samplerate": self.own_rate}


def speech(seconds: float, rate: float = 16_000) -> Any:
    """A 440 Hz tone, loud enough to be more than digital silence."""
    t = np.arange(int(seconds * rate)) / rate
    return (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def silence(seconds: float, rate: float = 16_000) -> Any:
    return np.zeros(int(seconds * rate), np.float32)


class FakeTTS:
    sample_rate = 24_000

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.said: list[tuple[str, str]] = []

    @contextlib.contextmanager
    def stream(self, text: str, voice: str) -> Iterator[Iterator[Any]]:
        self.said.append((text, voice))
        if self.error:
            raise self.error
        yield iter([np.full(1920, 0.5, np.float32) for _ in range(3)])


class FakeListener:
    """text: what it hears, or what it raises."""

    def __init__(self, text: Any = "Turn off the kitchen lights.") -> None:
        self.text = text
        self.heard: list[Any] = []

    def hear(self, recorded: Any) -> str:
        self.heard.append(recorded)
        if isinstance(self.text, BaseException):
            raise self.text
        return self.text


class FakeUI:
    def __init__(self, agree: bool = True, send: bool = True) -> None:
        self.said: list[str] = []
        self.answer = agree
        self.send = send
        self.heard: list[str] = []

    def info(self, text: str) -> None:
        self.said.append(text)

    warn = error = info

    def agree(self, question: str) -> bool:
        self.said.append(question)
        return self.answer

    def send_heard(self, text: str) -> bool:
        self.heard.append(text)
        return self.send


def make_voice(
    sd: FakeSd | None = None,
    listener: Any = None,
    tts: FakeTTS | None = None,
    ui: FakeUI | None = None,
    enter: Any = lambda: None,
) -> tuple[voice.Voice, FakeSd, FakeUI]:
    sd = sd or FakeSd()
    ui = ui or FakeUI()
    talk = voice.Voice(
        sd,
        listener or FakeListener(),
        voice.Speaker(tts or FakeTTS(), sd),
        ui,
        wait_for_enter=enter,
    )
    return talk, sd, ui


def wait_played(talk: voice.Voice) -> None:
    speech = talk._speech
    assert speech is not None
    assert speech.player.done.wait(5)


# -- turning a reply into speech


@pytest.mark.parametrize(
    ("reply", "spoken"),
    [
        (
            "**Done.** The `kitchen` lights are *off*.",
            "Done. The kitchen lights are off.",
        ),
        ("# Lights\nAll off", "Lights. All off."),
        ("- kitchen\n- hall", "kitchen. hall."),
        ("Two are on:\n1. kitchen\n2) hall", "Two are on: kitchen. hall."),
        ("- [x] milk\n- [ ] eggs", "milk. eggs."),
        ("The lights\nare off.", "The lights are off."),
        ("> quoted", "quoted."),
        ("See [the docs](https://example.com/a).", "See the docs."),
        (
            "It is at https://www.home-assistant.io/docs/x.",
            "It is at home-assistant.io.",
        ),
        ("Try www.example.com/page, then", "Try example.com, then."),
        ("![a photo](p.png) Here it is.", "Here it is."),
        ("Saved to my_notes_file.txt", "Saved to my_notes_file.txt."),
        ("Look in `__init__.py` and `a*b*c`", "Look in __init__.py and a*b*c."),
        ("~~off~~ on, _really_", "off on, really."),
        ("a <b>bold</b> word", "a bold word."),
        ("One.\n\n---\n\nTwo.", "One. Two."),
        ("Done!\n\n## Next\n\nNothing.", "Done! Next. Nothing."),
        ('He said "yes."', 'He said "yes."'),
        ("a\tb\x1b[31mc", "a b[31mc."),
        # A line broken with two spaces or a backslash ends a sentence.
        (
            "**Subject:** Budget review moved  \n**From:** Alice Chen",
            "Subject: Budget review moved. From: Alice Chen.",
        ),
        ("Line one\\\nLine two.", "Line one. Line two."),
        # ptts drops a dash between numbers, and the "to" with it.
        (
            "**Yoga** – 6:00–7:00 PM, on 2026-12-24",
            "Yoga – 6:00 to 7:00 PM, on 2026-12-24.",
        ),
        ("Pages 3 — 5", "Pages 3 to 5."),
        ("Call: 1:30 PM – 2:30 PM", "Call: 1:30 PM to 2:30 PM."),
        ("10am–11am, or 10 a.m. — 11 a.m.", "10am to 11am, or 10 a.m. to 11 a.m."),
        # A no-break space parts words, as a space does.
        ("At 2\u202fPM, with Alice\u00a0Chen", "At 2 PM, with Alice Chen."),
        ("Sent by Alice <alice@example.com>.", "Sent by Alice alice@example.com."),
        (
            "The docs are at <https://docs.python.org/3/>.",
            "The docs are at docs.python.org.",
        ),
        ("Done.</think> The lights are off.", "Done. The lights are off."),
        ("Line one<br>Line two.", "Line one Line two."),
        ("It is <b>off</b>.", "It is off."),
        ("On <!-- left out -->now", "On now."),
        (
            "Done.<!--\nleft out\n-->The lights are off.",
            "Done. The lights are off.",
        ),
        ("Done. <!-- left out --!> Off.", "Done. Off."),
        # A comment's marks the reply talks about are read.
        (
            "In Markdown, wrap a note in `<!--` and `-->` to hide it.",
            "In Markdown, wrap a note in <!-- and --> to hide it.",
        ),
        ("Add `<!-- more -->` where it ends.", "Add <!-- more --> where it ends."),
        (
            "Type <!-- to open one.\n\nThen A --> B is an arrow.",
            "Type <!-- to open one. Then A --> B is an arrow.",
        ),
        ("If x < 5 and y > 3, it is on", "If x < 5 and y > 3, it is on."),
        (
            "See [Python](https://en.wikipedia.org/wiki/Python_(language)) for more.",
            "See Python for more.",
        ),
        ("![chart](https://example.com/a_(b).png) Here it is.", "Here it is."),
        ("#\nThe lights are off.", "The lights are off."),
        ("# Lights #\nAll off", "Lights. All off."),
        ("Lights\n======\nAll off", "Lights. All off."),
        ("Lights\n---\nAll off", "Lights. All off."),
        ("- milk\n- \n- eggs", "milk. eggs."),
        ("- milk\n-\n- eggs", "milk. eggs."),
        ("Lights\n-\nAll off", "Lights. All off."),
        # A paragraph in parentheses the model wrote is read.
        ("Done.\n\n(I can dim the hall too.)", "Done. I can dim the hall too."),
        ("(1) Off. (2) On (dimmed)", "(1) Off. (2) On (dimmed)."),
    ],
)
def test_speakable_takes_the_markdown_out(reply: str, spoken: str) -> None:
    assert voice.speakable(reply) == spoken


def hearths_notes() -> list[str]:
    """Each note agent.py puts in a reply, filled in."""
    from hearth import agent

    return [
        value.format_map(collections.defaultdict(lambda: 25))
        for name, value in vars(agent).items()
        if name.endswith("_NOTE") and isinstance(value, str) and value.startswith("(")
    ]


@pytest.mark.parametrize("note", hearths_notes())
def test_speakable_leaves_out_hearths_notes_and_says_so(note: str) -> None:
    assert voice.speakable(f"The lights are off.\n\n{note}") == (
        f"The lights are off. {voice.REST_ON_SCREEN}"
    )
    assert voice.speakable(note) == voice.ALL_ON_SCREEN


def test_hearths_notes_are_told_by_their_text() -> None:
    from hearth import agent

    starts = voice._note_starts()
    assert len(starts) == len(hearths_notes()) >= 10
    assert "(Stopped after " in starts  # agent.STEPS_NOTE, the step limit's
    assert agent.STEPS_NOTE.format(steps=25).startswith("(Stopped after 25 steps.")
    # Long enough not to be taken for a paragraph the model wrote.
    assert min(len(start) for start in starts) >= len("(Stopped after ")


@pytest.mark.parametrize(
    ("reply", "spoken"),
    [
        ("Run this:\n```bash\nls\n\n(not a note)\n```\nDone.", "Run this: Done. "),
        ("```\nls\n```", ""),
        ("~~~\n```\nstill code\n~~~\nAfter.", "After. "),
        ("| Room | Light |\n|---|---|\n| hall | on |", ""),
        ("The rooms:\n\n| Room |\n|---|\n| hall |", "The rooms: "),
        # A "<!--" in code doesn't pair with a "-->" after it.
        (
            "Add this:\n```html\n<!-- TODO\n```\nThen close it with `-->`.\n"
            "```bash\nnpm run build\n```\nThat builds it.",
            "Add this: Then close it with -->. That builds it. ",
        ),
        (
            "| `<!--` | opens |\n|---|---|\nThen login --> home.",
            "Then login --> home. ",
        ),
    ],
)
def test_speakable_says_where_code_and_tables_are(reply: str, spoken: str) -> None:
    said = voice.speakable(reply)
    if spoken:
        assert said == spoken + voice.REST_ON_SCREEN
    else:
        assert said == voice.ALL_ON_SCREEN


@pytest.mark.parametrize("reply", ["", "   ", "🙂", "---", "**", "( )", "\u00a0"])
def test_speakable_is_empty_when_no_words_are_left(reply: str) -> None:
    assert voice.speakable(reply) == ""


# -- what voice needs installed


LINUX = ("linux", "x86_64")


def finds(monkeypatch: pytest.MonkeyPatch, *missing: str) -> None:
    """The extra's packages but `missing` are installed, on a processor
    whose features numpy doesn't say."""
    real = importlib.util.find_spec

    def find_spec(name: str, *args: Any) -> Any:
        return None if name in missing else (real(name, *args) or object())

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(voice, "cpu_features", dict)


def test_without_the_extra_voice_names_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finds(monkeypatch, "ptts")
    assert voice.problem(system=LINUX) == voice.INSTALL_HINT
    assert "uv sync --extra voice" in voice.INSTALL_HINT
    assert "--extra all" in voice.INSTALL_HINT
    finds(monkeypatch)
    assert voice.problem(system=LINUX) is None


def test_on_python_315_voice_says_listening_has_no_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finds(monkeypatch, "onnx_asr")
    hint = voice.problem((3, 15), LINUX)
    assert hint is not None and "no build for Python 3.15" in hint
    assert voice.problem((3, 13), LINUX) == voice.INSTALL_HINT
    finds(monkeypatch, "onnx_asr", "ptts")
    assert voice.problem((3, 15), LINUX) == voice.INSTALL_HINT


SYSTEMS = [
    (("win32", "AMD64"), True),
    (("win32", "ARM64"), True),
    (("win32", "x86"), False),  # 32-bit Windows
    (("linux", "x86_64"), True),
    (("linux", "aarch64"), True),
    (("darwin", "arm64"), True),
    (("darwin", "x86_64"), False),  # an Intel Mac: onnxruntime has no build
    (("linux", "armv7l"), False),
    (("freebsd14", "amd64"), False),
]


@pytest.mark.parametrize(("system", "builds"), SYSTEMS)
def test_voice_says_where_it_has_no_build(
    monkeypatch: pytest.MonkeyPatch, system: tuple[str, str], builds: bool
) -> None:
    finds(monkeypatch, *voice.MODULES)  # there, the extra installs none of them
    hint = voice.problem(system=system)
    if builds:
        assert hint == voice.INSTALL_HINT
    elif system == ("darwin", "x86_64"):  # an Intel Mac, or Rosetta
        assert hint == f"{voice.NO_BUILD_HINT}. {voice.ROSETTA_HINT}"
        assert "arm64 Python" in voice.ROSETTA_HINT
    else:
        assert hint == voice.NO_BUILD_HINT
    # It names the builds exactly, so that no system is told it has one.
    assert "64-bit Python on Windows" in voice.NO_BUILD_HINT
    assert "64-bit ARM (aarch64)" in voice.NO_BUILD_HINT


@pytest.mark.parametrize(("system", "builds"), SYSTEMS)
def test_voice_finds_the_system_it_runs_on(
    monkeypatch: pytest.MonkeyPatch, system: tuple[str, str], builds: bool
) -> None:
    finds(monkeypatch, *voice.MODULES)
    monkeypatch.setattr(sys, "platform", system[0])
    monkeypatch.setattr(platform, "machine", lambda: system[1])
    monkeypatch.setattr(sys, "maxsize", 2**63 - 1)
    hint = voice.problem()
    assert (hint == voice.INSTALL_HINT) is builds
    assert hint is not None and (hint.startswith(voice.NO_BUILD_HINT) is not builds)


@pytest.mark.parametrize("system", [("win32", "AMD64"), ("linux", "aarch64")])
def test_a_32_bit_python_has_no_build(
    monkeypatch: pytest.MonkeyPatch, system: tuple[str, str]
) -> None:
    # 32-bit Python on 64-bit Windows, or Raspberry Pi OS's on a 64-bit kernel:
    # the markers take them for the 64-bit one.
    finds(monkeypatch, *voice.MODULES)
    assert voice.problem(system=system, sixty_four_bit=False) == voice.NO_BUILD_HINT
    monkeypatch.setattr(sys, "platform", system[0])
    monkeypatch.setattr(platform, "machine", lambda: system[1])
    monkeypatch.setattr(sys, "maxsize", 2**31 - 1)
    assert voice.problem() == voice.NO_BUILD_HINT


@pytest.mark.parametrize(("system", "builds"), SYSTEMS)
def test_the_extra_installs_its_packages_where_voice_has_a_build(
    system: tuple[str, str], builds: bool
) -> None:
    import tomllib

    markers = pytest.importorskip("packaging.markers")
    project = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )
    where = {
        "sys_platform": system[0],
        "platform_machine": system[1],
        "python_version": "3.13",
        "python_full_version": "3.13.0",
    }
    for requirement in project["project"]["optional-dependencies"]["voice"]:
        marker = requirement.partition(";")[2]
        assert marker and markers.Marker(marker).evaluate(where) is builds, requirement


def test_on_python_315_the_extra_leaves_only_listening_out() -> None:
    import tomllib

    markers = pytest.importorskip("packaging.markers")
    project = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )
    where = {
        "sys_platform": "win32",
        "platform_machine": "AMD64",
        "python_version": "3.15",
        "python_full_version": "3.15.0",
    }
    kept = {
        requirement.partition("==")[0].partition(">=")[0].partition("[")[0]
        for requirement in project["project"]["optional-dependencies"]["voice"]
        if markers.Marker(requirement.partition(";")[2]).evaluate(where)
    }
    assert kept == {"ptts", "sounddevice", "numpy"}  # onnx-asr has no build


@pytest.mark.parametrize(
    ("system", "features", "said"),
    [
        (("win32", "AMD64"), {"AVX2": False, "FMA3": True, "F16C": True}, True),
        (LINUX, {"AVX2": True, "FMA3": False, "F16C": True}, True),
        (LINUX, {"AVX2": True, "FMA3": True, "F16C": False}, True),
        (LINUX, {"AVX2": True, "FMA3": True, "F16C": True}, False),
        (LINUX, {}, False),  # a numpy that doesn't say: ptts is tried
        (("linux", "aarch64"), {"AVX2": False}, False),
        (("darwin", "arm64"), {"AVX2": False}, False),
    ],
)
def test_a_processor_ptts_cant_run_on_is_said_before_it_loads(
    monkeypatch: pytest.MonkeyPatch,
    system: tuple[str, str],
    features: dict[str, bool],
    said: bool,
) -> None:
    finds(monkeypatch)
    monkeypatch.setattr(voice, "cpu_features", lambda: features)
    assert (voice.problem(system=system) == voice.OLD_PROCESSOR_HINT) is said


def test_a_processor_numpy_cant_run_on_is_said_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def old_processor() -> dict[str, bool]:
        raise RuntimeError(
            "NumPy was built with baseline optimizations: (X86_V2) but your "
            "machine doesn't support: (X86_V2)."
        )

    finds(monkeypatch)
    monkeypatch.setattr(voice, "cpu_features", old_processor)
    assert voice.problem(system=LINUX) == voice.OLD_PROCESSOR_HINT


def test_the_processors_features_come_from_numpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    features = voice.cpu_features()
    assert features and all(isinstance(on, bool) for on in features.values())
    if platform.machine().lower() in ("x86_64", "amd64"):
        assert {"AVX2", "FMA3", "F16C"} <= features.keys()
    moved = types.ModuleType("numpy._core._multiarray_umath")
    monkeypatch.setitem(sys.modules, "numpy._core._multiarray_umath", moved)
    assert voice.cpu_features() == {}


def importing(monkeypatch: pytest.MonkeyPatch, error: Exception) -> list[str]:
    """Make `import sounddevice` raise `error`; the list counts the tries."""
    tries: list[str] = []
    real = builtins.__import__

    def fake(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sounddevice":
            tries.append(name)
            raise error
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    monkeypatch.setattr(voice, "_sounddevice_error", None)
    return tries


def test_sounddevice_missing_gives_the_install_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    monkeypatch.setattr(voice, "_sounddevice_error", None)
    with pytest.raises(voice.VoiceError, match="uv sync --extra voice"):
        LOAD_SOUNDDEVICE()


@pytest.mark.parametrize(
    ("wsl", "hint"),
    [(False, "sudo apt install libportaudio2"), (True, voice.WSL_PACKAGES)],
)
def test_no_portaudio_says_what_to_install(
    monkeypatch: pytest.MonkeyPatch, wsl: bool, hint: str
) -> None:
    # As sounddevice does on Linux without libportaudio2.
    importing(monkeypatch, OSError("PortAudio library not found"))
    monkeypatch.setattr(voice, "is_wsl", lambda: wsl)
    with pytest.raises(voice.VoiceError, match=hint):
        LOAD_SOUNDDEVICE()


def test_a_failed_import_of_sounddevice_is_tried_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tries = importing(monkeypatch, RuntimeError("Error initializing PortAudio"))
    for _ in range(2):
        with pytest.raises(voice.VoiceError, match="PortAudio would not start"):
            LOAD_SOUNDDEVICE()
    assert tries == ["sounddevice"]


# -- the models


def test_the_models_go_in_a_folder_named_for_their_commit(tmp_path: Path) -> None:
    assert voice.LISTENING.folder(tmp_path) == (
        tmp_path / "voice" / "parakeet-tdt-0.6b-v2-onnx-13288b36"
    )
    assert voice.megabytes(voice.missing_bytes(tmp_path)) == "711 MB"


def test_download_fetches_only_the_missing_files_at_the_pinned_commits(
    tmp_path: Path,
) -> None:
    there = voice.SPEAKING.folder(tmp_path) / "model.q8.gguf"
    there.parent.mkdir(parents=True)
    there.write_bytes(b"")
    fetched: list[tuple[str, str, str, Path, Any]] = []

    def fetch(
        repo: str, path: str, *, revision: str, local_dir: Path, token: Any
    ) -> str:
        fetched.append((repo, path, revision, local_dir, token))
        (local_dir / path).parent.mkdir(parents=True, exist_ok=True)
        (local_dir / path).write_bytes(b"")
        return str(local_dir / path)

    voice.download(tmp_path, fetch)
    assert len(fetched) == 8  # nine files, one there already
    assert ("gradium/phonon-31m-en", "model.q8.gguf") not in [f[:2] for f in fetched]
    for repo, _, revision, local_dir, token in fetched:
        model = next(m for m in voice.DOWNLOADS if m.repo == repo)
        assert (revision, local_dir, token) == (
            model.revision,
            model.folder(tmp_path),
            False,
        )
    assert voice.missing_bytes(tmp_path) == 0
    voice.download(tmp_path, fetch)
    assert len(fetched) == 8


def loaded(listener: Any = None) -> Any:
    def load(home: Path, sd: Any) -> tuple[Any, Any]:
        return listener or FakeListener(), voice.Speaker(FakeTTS(), sd)

    return load


def got_all(home: Path) -> None:
    for model in voice.DOWNLOADS:
        for path, _ in model.files:
            (model.folder(home) / path).parent.mkdir(parents=True, exist_ok=True)
            (model.folder(home) / path).write_bytes(b"")


@pytest.fixture
def with_extra(monkeypatch: pytest.MonkeyPatch) -> FakeSd:
    sd = FakeSd()
    monkeypatch.setattr(voice, "problem", lambda: None)
    monkeypatch.setattr(voice, "load_sounddevice", lambda: sd)
    return sd


def test_start_asks_before_downloading_and_a_no_leaves_voice_off(
    tmp_path: Path, with_extra: FakeSd
) -> None:
    ui = FakeUI(agree=False)
    fetched: list[Any] = []
    assert voice.start(tmp_path, ui, load=loaded(), fetch=fetched.append) is None
    assert fetched == []
    assert "about 711 MB" in ui.said[0] and "Hugging Face" in ui.said[0]
    assert ui.said[1:] == ["Download them now?", "Voice is off."]


def test_start_downloads_when_the_user_agrees(
    tmp_path: Path, with_extra: FakeSd
) -> None:
    ui = FakeUI(agree=True)

    def fetch(repo: str, path: str, **kw: Any) -> None:
        (kw["local_dir"] / path).parent.mkdir(parents=True, exist_ok=True)
        (kw["local_dir"] / path).write_bytes(b"")

    talk = voice.start(tmp_path, ui, load=loaded(), fetch=fetch)
    assert isinstance(talk, voice.Voice)
    assert voice.missing_bytes(tmp_path) == 0


def test_start_with_the_models_there_asks_nothing(
    tmp_path: Path, with_extra: FakeSd
) -> None:
    got_all(tmp_path)
    ui = FakeUI(agree=False)
    assert voice.start(tmp_path, ui, load=loaded()) is not None
    assert ui.said == ["Loading the voice models..."]


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (OSError("No route to host"), "Couldn't download the voice models: No route"),
        (KeyboardInterrupt(), "Stopped. The files downloaded are kept"),
    ],
)
def test_start_says_when_the_download_stops(
    tmp_path: Path, with_extra: FakeSd, error: BaseException, said: str
) -> None:
    def fetch(*args: Any, **kwargs: Any) -> None:
        raise error

    ui = FakeUI()
    assert voice.start(tmp_path, ui, load=loaded(), fetch=fetch) is None
    assert ui.said[-1].startswith(said)


def test_start_says_how_to_mend_models_that_wont_load(
    tmp_path: Path, with_extra: FakeSd
) -> None:
    got_all(tmp_path)

    def load(home: Path, sd: Any) -> Any:
        raise RuntimeError("protobuf parsing failed")

    ui = FakeUI()
    assert voice.start(tmp_path, ui, load=load) is None
    assert "protobuf parsing failed" in ui.said[-1]
    assert f"Removing {tmp_path / 'voice'} downloads them again" in ui.said[-1]


def test_start_without_the_extra_or_portaudio_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = FakeUI()
    monkeypatch.setattr(voice, "problem", lambda: voice.INSTALL_HINT)
    assert voice.start(tmp_path, ui, load=loaded()) is None
    monkeypatch.setattr(voice, "problem", lambda: None)
    assert voice.start(tmp_path, ui, load=loaded()) is None  # conftest's refusal
    assert ui.said == [f"{voice.INSTALL_HINT}.", "The tests use no sound devices."]


# -- recording


def test_recording_leaves_out_the_silent_start() -> None:
    sd = FakeSd([silence(0.36), speech(0.5), speech(0.5)])
    said: list[str] = []
    recorded = audio.record(sd, lambda: None, said.append)
    assert recorded.size == 16_000
    assert said == ["Listening. Enter stops it, Ctrl-C cancels."]
    assert sd.events == ["start", "stop", "close"]


@pytest.mark.parametrize("key", [KeyboardInterrupt, EOFError])
def test_ctrl_c_cancels_a_recording(key: type[BaseException]) -> None:
    sd = FakeSd()
    said: list[str] = []

    def enter() -> None:
        raise key

    assert audio.record(sd, enter, said.append) is None
    assert said[-1] == "Cancelled."
    assert sd.events == ["start", "abort", "close"]


def test_a_microphone_that_refuses_16_khz_is_recorded_at_its_own_rate() -> None:
    # As WASAPI does.
    sd = FakeSd([speech(1.0, 48_000)], input_rates=(48_000,))
    recorded = audio.record(sd, lambda: None, lambda text: None)
    assert recorded.size == 16_000


def test_a_long_recording_keeps_its_first_seconds() -> None:
    sd = FakeSd([speech(1.0)] * 3)
    said: list[str] = []
    recorded = audio.record(sd, lambda: None, said.append, longest=2)
    assert recorded.size == 32_000
    assert said[-1] == "Only the first 2 seconds were kept."


def test_a_missing_microphone_is_a_device_error() -> None:
    with pytest.raises(
        audio.DeviceError, match="Can't open the microphone: Error querying"
    ):
        audio.record(FakeSd(devices=False), lambda: None, lambda text: None)


def test_resampling_keeps_speech_and_cuts_what_would_fold_back() -> None:
    rate = 48_000
    t = np.arange(rate) / rate
    low = audio.resample(np.sin(2 * np.pi * 1_000 * t).astype(np.float32), rate, 16_000)
    high = audio.resample(
        np.sin(2 * np.pi * 12_000 * t).astype(np.float32), rate, 16_000
    )
    assert low.size == high.size == 16_000
    assert np.sqrt(np.mean(low[200:-200] ** 2)) > 0.6
    assert np.sqrt(np.mean(high[200:-200] ** 2)) < 0.05


# -- listening


def test_listen_sends_what_was_heard_once_the_user_says_so() -> None:
    listener = FakeListener()
    talk, sd, ui = make_voice(FakeSd([silence(0.4), speech(1.0)]), listener)
    assert talk.listen() == "Turn off the kitchen lights."
    assert ui.heard == ["Turn off the kitchen lights."]
    assert listener.heard[0].size == 16_000


def test_listen_sends_nothing_when_the_user_says_no() -> None:
    talk, _, ui = make_voice(ui=FakeUI(send=False))
    assert talk.listen() is None
    assert ui.said[-1] == "Not sent."


@pytest.mark.parametrize(
    ("blocks", "text", "said"),
    [
        ([silence(1.0)], "Mm.", voice.SILENT_HINT),
        ([speech(0.2)], "Mm.", "Heard nothing: that was too short."),
        ([speech(1.0)], "", "Heard nothing."),
        ([speech(1.0)], RuntimeError("bad input"), "Couldn't make out the recording"),
    ],
)
def test_listen_sends_nothing_when_nothing_was_heard(
    blocks: list[Any], text: Any, said: str
) -> None:
    talk, _, ui = make_voice(FakeSd(blocks), FakeListener(text))
    assert talk.listen() is None
    assert ui.said[-1].startswith(said)
    assert ui.heard == []


@pytest.mark.parametrize("wsl", [False, True])
def test_listen_without_a_microphone_says_why(
    monkeypatch: pytest.MonkeyPatch, wsl: bool
) -> None:
    monkeypatch.setattr(voice, "is_wsl", lambda: wsl)
    talk, _, ui = make_voice(FakeSd(devices=False))
    assert talk.listen() is None
    assert ui.said[-1].startswith(
        "Can't open the microphone: Error querying device -1."
    )
    assert ("wsl --shutdown" in ui.said[-1]) is wsl


@pytest.mark.parametrize("at", ["open input", "start input"])
def test_ctrl_c_as_the_microphone_opens_cancels_and_lets_it_go(at: str) -> None:
    sd = FakeSd()
    sd.ctrl_c_at = at
    talk, _, ui = make_voice(sd)
    assert talk.listen() is None
    assert ui.said == ["Cancelled."]
    assert sd.events == (["close"] if at == "open input" else ["start", "close"])
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_ctrl_c_is_held_only_where_python_takes_it() -> None:
    errors: list[BaseException] = []

    def off_the_main_thread() -> None:  # which takes no signals
        try:
            with audio.ctrl_c_held():
                pass
        except Exception as exc:  # noqa: BLE001 - checked below
            errors.append(exc)

    thread = threading.Thread(target=off_the_main_thread)
    thread.start()
    thread.join()
    assert errors == []

    def someone_elses(signum: int, frame: Any) -> None:
        pass

    before = signal.signal(signal.SIGINT, someone_elses)
    try:
        with audio.ctrl_c_held():
            assert signal.getsignal(signal.SIGINT) is someone_elses
        assert signal.getsignal(signal.SIGINT) is someone_elses
    finally:
        signal.signal(signal.SIGINT, before)


def test_ctrl_c_while_hearing_cancels() -> None:
    talk, _, ui = make_voice(listener=FakeListener(KeyboardInterrupt()))
    assert talk.listen() is None
    assert ui.said[-1] == "Cancelled."


# -- speaking


def test_a_reply_is_read_aloud_without_its_markdown() -> None:
    tts = FakeTTS()
    talk, sd, ui = make_voice(tts=tts)
    talk.speak("**Done.** The lights are off.")
    wait_played(talk)
    assert tts.said == [("Done. The lights are off.", "Juniper")]
    sound = sd.outputs[0].sound()
    assert np.count_nonzero(sound) == 3 * 1920  # every chunk, and nothing else
    talk.quiet()
    assert ui.said == []


def test_speech_plays_at_the_speakers_own_rate_when_they_refuse_24_khz() -> None:
    talk, sd, _ = make_voice(FakeSd(output_rates=(48_000,)))
    talk.speak("The lights are off.")
    wait_played(talk)
    assert sd.outputs[0].samplerate == 48_000
    assert np.count_nonzero(sd.outputs[0].sound()) == pytest.approx(2 * 3 * 1920, abs=3)


def test_a_reply_with_nothing_to_say_is_not_read() -> None:
    tts = FakeTTS()
    talk, sd, _ = make_voice(tts=tts)
    talk.speak("---")
    assert tts.said == [] and sd.outputs == []


def test_a_reply_that_is_only_hearths_note_says_where_it_is() -> None:
    from hearth.agent import DECLINED_NOTE

    tts = FakeTTS()
    talk, _, _ = make_voice(tts=tts)
    talk.speak(DECLINED_NOTE.format(tool="bash"))
    wait_played(talk)
    assert tts.said == [(voice.ALL_ON_SCREEN, "Juniper")]
    talk.quiet()


def test_quiet_stops_the_reply_being_read() -> None:
    talk, sd, _ = make_voice()
    talk.speak("The lights are off.")
    talk.quiet()
    assert "abort output" in sd.events
    talk.quiet()  # nothing playing: nothing to do


def test_a_new_reply_stops_the_one_still_being_read() -> None:
    talk, sd, _ = make_voice()
    talk.speak("The lights are off.")
    first = talk._speech
    talk.speak("The door is locked.")
    assert first is not None and first.player.stream.aborted.is_set()
    assert talk._speech is not first
    talk.quiet()


def test_a_reply_that_cant_be_made_into_speech_is_said_at_the_next_prompt() -> None:
    talk, _, ui = make_voice(tts=FakeTTS(ValueError("nothing to synthesize")))
    talk.speak("The lights are off.")
    wait_played(talk)
    assert ui.said == []
    talk.quiet()
    assert ui.said == [
        "Couldn't read the reply aloud: ValueError: nothing to synthesize"
    ]


def test_speakers_that_wont_open_are_said_at_once() -> None:
    talk, _, ui = make_voice(FakeSd(devices=False))
    talk.speak("The lights are off.")
    assert ui.said == ["Can't open the speakers: Error querying device -1."]


def test_speakers_that_open_but_wont_start_are_let_go() -> None:
    sd = FakeSd()
    sd.output_start_error = PortAudioError("Device unavailable", -9985)
    talk, _, ui = make_voice(sd)
    talk.speak("The lights are off.")
    talk.speak("The door is locked.")
    assert ui.said == ["Can't use the speakers: ('Device unavailable', -9985)."] * 2
    # sounddevice closes a stream only when told to.
    assert sd.events == ["abort output", "close output"] * 2
    assert talk._speech is None


@pytest.mark.parametrize("at", ["open output", "start output"])
def test_ctrl_c_as_the_speakers_open_stops_the_reading(at: str) -> None:
    sd = FakeSd()
    sd.ctrl_c_at = at
    talk, _, ui = make_voice(sd)
    talk.speak("The lights are off.")  # and the chat goes on
    assert talk._speech is None and ui.said == []
    # The speakers it opened are let go.
    assert sd.events == ["abort output", "close output"]
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_ctrl_c_while_the_reading_stops_still_lets_the_speakers_go() -> None:
    talk, sd, ui = make_voice()
    talk.speak("The lights are off.")
    speech = talk._speech
    sd.abort_error = KeyboardInterrupt()
    talk.quiet()  # and the chat goes on
    assert speech is not None and speech.player.done.is_set()
    assert sd.events == ["abort output", "close output"]
    assert ui.said == []


def test_the_player_ends_after_its_last_chunk_and_fills_gaps_with_silence() -> None:
    player = audio.Player(FakeSd(), 24_000)
    block = np.ones((4, 1), np.float32)
    player.push([0.5, 0.5])
    player._callback(block, 4, None, None)  # the next chunk is not made yet
    assert block[:, 0].tolist() == [0.5, 0.5, 0, 0]
    player.push([0.25] * 6)
    player.end()
    player._callback(block, 4, None, None)
    assert block[:, 0].tolist() == [0.25] * 4
    with pytest.raises(CallbackStop):
        player._callback(block, 4, None, None)
    assert block[:, 0].tolist() == [0.25, 0.25, 0, 0]
    player.stop()
    player.stop()


# -- for hearth --doctor


def test_report_names_the_devices_and_the_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(voice, "load_sounddevice", FakeSd)
    assert voice.report(tmp_path) == (
        "Voice: microphone Microphone Array, speakers Speakers, models not "
        "downloaded yet (about 711 MB; /voice asks first)."
    )
    got_all(tmp_path)
    assert voice.report(tmp_path).endswith(f"models in {tmp_path / 'voice'}.")


@pytest.mark.parametrize("wsl", [False, True])
def test_report_without_devices_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wsl: bool
) -> None:
    monkeypatch.setattr(voice, "load_sounddevice", lambda: FakeSd(devices=False))
    monkeypatch.setattr(voice, "is_wsl", lambda: wsl)
    line = voice.report(tmp_path)
    assert line.startswith("Voice: no microphone found, no speakers found,")
    assert (voice.WSL_PACKAGES in line) is wsl


def test_report_says_what_sounddevice_needs(tmp_path: Path) -> None:
    assert voice.report(tmp_path) == "The tests use no sound devices."


# -- the prompt


def test_voice_mode_adds_a_section_at_the_end_of_the_prompt(tmp_path: Path) -> None:
    def prompt(on: bool) -> str:
        return build_system_prompt(
            tmp_path, tmp_path / "none", "m", datetime(2026, 1, 2), voice=on
        )

    typed, spoken = prompt(False), prompt(True)
    assert spoken == f"{typed}\n\n{VOICE_SECTION}"
    assert "read aloud" in VOICE_SECTION and "no Markdown" in VOICE_SECTION
    assert "Voice mode" not in typed


def test_the_agent_asks_for_spoken_replies_while_voice_is_on(tmp_path: Path) -> None:
    from hearth.llm import Completion

    from .test_assistant_agent import FakeModel
    from .test_assistant_agent import make_agent as make_model_agent

    settings = Settings(home=tmp_path / "home", max_steps=5)
    model = FakeModel(Completion("Off."), Completion("On."))
    agent = make_model_agent(model, settings, tmp_path)
    agent.run("hi")
    settings.voice = True
    agent.run("hi")
    typed, spoken = (request[0]["content"] for request in model.requests)
    assert spoken == f"{typed}\n\n{VOICE_SECTION}"


# -- the chat


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    for name in [
        "HEARTH_BASE_URL",
        "LEMONADE_BASE_URL",
        "HEARTH_MODEL",
        "HEARTH_BACKEND",
    ]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path / "home"))
    return Settings(
        base_url="http://lemonade.test/v1", backend="lemonade", home=tmp_path / "home"
    )


@pytest.fixture
def ui() -> cli.TerminalUI:
    return cli.TerminalUI(out=io.StringIO(), color=False)


class FakeVoice:
    """voice.Voice in the chat: what it heard, said, and was told."""

    def __init__(self, *heard: str | None) -> None:
        self.heard = list(heard)
        self.spoken: list[str] = []
        self.calls: list[str] = []

    def listen(self) -> str | None:
        self.calls.append("listen")
        return self.heard.pop(0)

    def speak(self, reply: str) -> None:
        self.calls.append("speak")
        self.spoken.append(reply)

    def quiet(self) -> None:
        self.calls.append("quiet")

    def close(self) -> None:
        self.calls.append("close")


class Voices:
    """voice.start in the chat: each start takes the next voice made ready."""

    def __init__(self) -> None:
        self.ready: list[FakeVoice] = []
        self.started: list[FakeVoice] = []

    def start(self, home: Path, ui: Any) -> FakeVoice:
        self.started.append(self.ready.pop(0) if self.ready else FakeVoice())
        return self.started[-1]


@pytest.fixture
def voices(monkeypatch: pytest.MonkeyPatch) -> Voices:
    started = Voices()
    monkeypatch.setattr(cli, "stdin_is_terminal", lambda: True)
    monkeypatch.setattr(voice, "start", started.start)
    return started


def test_with_voice_on_enter_on_an_empty_line_talks_and_the_reply_is_read(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
    voices: Voices,
) -> None:
    voices.ready.append(FakeVoice("Turn off the kitchen lights.", None))
    agent, client = make_agent(settings, tmp_path, ui)
    at_keyboard(monkeypatch, "", "", "/exit")
    assert cli.repl(agent, client, ui, voice_on=True) == 0
    talk = voices.started[0]
    assert users(agent) == ["Turn off the kitchen lights."]
    assert talk.spoken == ["Hello from the NPU"]
    # Each key at the prompt stops the reply being read; leaving closes voice.
    assert talk.calls == [
        "quiet",
        "listen",
        "speak",
        "quiet",
        "listen",
        "quiet",
        "close",
    ]
    assert settings.voice is True
    assert "Voice is on: press Enter on an empty line to talk" in output(ui)


def test_what_was_said_is_a_message_even_with_a_slash(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
    voices: Voices,
) -> None:
    voices.ready.append(FakeVoice("/reset"))
    agent, client = make_agent(settings, tmp_path, ui)
    at_keyboard(monkeypatch, "", "/exit")
    assert cli.repl(agent, client, ui, voice_on=True) == 0
    assert users(agent) == ["/reset"]


def test_ctrl_c_at_the_prompt_stops_the_reply_being_read(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
    voices: Voices,
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    keys: list[str | BaseException] = ["hi", KeyboardInterrupt(), "/exit"]

    def read(prompt: str = "") -> str:
        key = keys.pop(0)
        if isinstance(key, BaseException):
            raise key
        return key

    monkeypatch.setattr("builtins.input", read)
    monkeypatch.setattr(cli, "lines_waiting", lambda: False)
    assert cli.repl(agent, client, ui, voice_on=True) == 0
    talk = voices.started[0]
    assert talk.spoken == ["Hello from the NPU"]
    # The Ctrl-C after the reply is the second quiet.
    assert talk.calls == ["quiet", "speak", "quiet", "quiet", "close"]


def test_a_turn_that_failed_is_not_read(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
    voices: Voices,
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)

    def run(text: str, *args: Any) -> str:
        raise KeyboardInterrupt  # Ctrl-C while the model writes

    monkeypatch.setattr(agent, "run", run)
    at_keyboard(monkeypatch, "hi", "/exit")
    assert cli.repl(agent, client, ui, voice_on=True) == 0
    assert voices.started[0].spoken == []
    assert "(stopped)" in output(ui)


def test_an_empty_block_does_not_record(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
    voices: Voices,
) -> None:
    # Only Enter on an empty line is the key to talk.
    agent, client = make_agent(settings, tmp_path, ui)
    at_keyboard(monkeypatch, '"""', '"""', "/exit")
    assert cli.repl(agent, client, ui, voice_on=True) == 0
    assert "listen" not in voices.started[0].calls


def test_slash_voice_turns_voice_on_and_off(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
    voices: Voices,
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    on: list[bool] = []
    real_run = agent.run

    def run(text: str, *args: Any) -> str:
        on.append(settings.voice)
        return real_run(text, *args)

    monkeypatch.setattr(agent, "run", run)
    at_keyboard(monkeypatch, "typed", "/voice", "hi", "/voice now", "/voice", "", "bye")
    assert cli.repl(agent, client, ui) == 0
    assert len(voices.started) == 1 and voices.started[0].calls[-1] == "close"
    assert voices.started[0].spoken == ["Hello from the NPU"]
    assert on == [False, True, False]
    text = output(ui)
    assert "/voice turns voice on, or off again: it takes nothing after it." in text
    assert "Voice is off." in text


def test_without_voice_an_empty_line_sends_nothing(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
    voices: Voices,
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    at_keyboard(monkeypatch, "", "/exit")
    assert cli.repl(agent, client, ui) == 0
    assert users(agent) == [] and voices.started == []


def test_voice_that_wont_start_leaves_the_chat_typed(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "stdin_is_terminal", lambda: True)
    monkeypatch.setattr(voice, "start", lambda home, ui: None)
    agent, client = make_agent(settings, tmp_path, ui)
    at_keyboard(monkeypatch, "", "hi", "/exit")
    assert cli.repl(agent, client, ui, voice_on=True) == 0
    assert users(agent) == ["hi"]
    assert settings.voice is False


def test_voice_needs_a_terminal(
    settings: Settings,
    tmp_path: Path,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "stdin_is_terminal", lambda: False)
    agent, _ = make_agent(settings, tmp_path, ui)
    assert cli.start_voice(agent, ui) is None
    assert "Voice needs a terminal" in output(ui)


@pytest.mark.parametrize(
    ("args", "terminal", "message"),
    [
        (["--voice", "-p", "hi"], True, "--voice is for the chat"),
        (["--voice"], False, "--voice needs a terminal"),
    ],
)
def test_main_refuses_voice_without_a_chat_at_a_terminal(
    settings: Settings,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    terminal: bool,
    message: str,
) -> None:
    monkeypatch.setattr(cli, "stdin_is_terminal", lambda: terminal)
    assert cli.main(args) == 2
    assert message in capsys.readouterr().out


def test_main_starts_the_chat_with_voice_on(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    voices: Voices,
) -> None:
    from hearth.llm import LemonadeClient

    monkeypatch.setattr(
        cli,
        "connect",
        lambda s: LemonadeClient("http://lemonade.test/v1", transport=fake_lemonade()),
    )
    at_keyboard(monkeypatch)
    assert cli.main(["--voice", "--cwd", str(tmp_path)]) == 0
    assert voices.started[0].calls == ["quiet", "close"]


def test_help_and_the_flag_name_voice(
    settings: Settings, tmp_path: Path, ui: cli.TerminalUI
) -> None:
    agent, client = make_agent(settings, tmp_path, ui)
    assert cli.handle_command("/help", agent, client, ui)
    assert "/voice           talk instead of typing" in output(ui)
    assert cli.parse_args(["--voice"]).voice is True
    assert cli.parse_args([]).voice is False
    assert Settings().voice is False


@pytest.mark.parametrize(
    ("answer", "sent"),
    [("", True), ("y", True), (" YES ", True), ("n", False), ("no", False),
     (KeyboardInterrupt(), False), (EOFError(), False)],
)  # fmt: skip
def test_the_heard_text_is_sent_on_enter(
    ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch, answer: Any, sent: bool
) -> None:
    def read(prompt: str = "") -> str:
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr("builtins.input", read)
    history: list[str] = []
    monkeypatch.setitem(
        sys.modules, "readline", types.SimpleNamespace(add_history=history.append)
    )
    assert ui.send_heard("Turn off the \x1b[2Jlights.") is sent
    assert output(ui).startswith("Heard: Turn off the \\x1b[2Jlights.\n")
    # Words not sent are one Up away at the prompt, to put right.
    assert history == ([] if sent else ["Turn off the \x1b[2Jlights."])


@pytest.mark.parametrize(
    ("answer", "typed"),
    [("", []), ("n", ["Turn off the [2Jlights. Now\r"]),
     (EOFError(), ["Turn off the [2Jlights. Now\r"])],
)  # fmt: skip
def test_words_not_sent_are_typed_back_into_the_console(
    ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch, answer: Any, typed: list[str]
) -> None:
    # The Windows console has no history to add to, but keeps each line it
    # reads, so the words are typed into it and read back: Up brings them
    # back there too (#168).
    monkeypatch.delitem(sys.modules, "readline", raising=False)
    answers = [answer, "Turn off the [2Jlights. Now"]
    prompts: list[str] = []

    def read(prompt: str = "") -> str:
        prompts.append(prompt)
        given = answers.pop(0)
        if isinstance(given, BaseException):
            raise given
        return given

    keys: list[str] = []

    def type_in(text: str) -> bool:
        keys.append(text)
        return True

    def clear() -> None:
        pytest.fail("the words typed in were read back, and nothing is left")

    monkeypatch.setattr("builtins.input", read)
    monkeypatch.setattr(cli, "console_key_waiting", lambda: False)
    monkeypatch.setattr(cli, "type_into_console", type_in)
    monkeypatch.setattr(cli, "clear_console_input", clear)
    assert ui.send_heard("Turn off the \x1b[2Jlights.\nNow") is (answer == "")
    assert keys == typed
    # Read back once the console has them, to show them and keep them.
    assert prompts == ["Send it? [Enter] yes / [n]o: "] + [""] * len(typed)
    assert output(ui).endswith("Up brings it back: ") is bool(typed)


@pytest.mark.parametrize(
    ("typing", "reading"),
    [(KeyboardInterrupt(), "Turn off the lights."), (None, KeyboardInterrupt()),
     (None, EOFError())],
)  # fmt: skip
def test_words_typed_in_and_not_read_back_are_thrown_away(
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
    typing: BaseException | None,
    reading: Any,
) -> None:
    # A Ctrl-C once the words are typed in, and before they are read back,
    # would leave them for the prompt to send, or for the shell to run once
    # Hearth ends.
    monkeypatch.delitem(sys.modules, "readline", raising=False)
    answers = ["n", reading]

    def read(prompt: str = "") -> str:
        given = answers.pop(0)
        if isinstance(given, BaseException):
            raise given
        return given

    def type_in(text: str) -> bool:
        if typing is not None:
            raise typing  # Ctrl-C as the keys go in
        return True

    cleared: list[bool] = []

    def clear() -> None:
        cleared.append(True)

    monkeypatch.setattr("builtins.input", read)
    monkeypatch.setattr(cli, "console_key_waiting", lambda: False)
    monkeypatch.setattr(cli, "type_into_console", type_in)
    monkeypatch.setattr(cli, "clear_console_input", clear)
    try:
        sent = ui.send_heard("Turn off the lights.")
    except KeyboardInterrupt:
        pytest.fail("the Ctrl-C ended Hearth, leaving the words for the shell")
    assert sent is False
    assert cleared == [True]
    assert output(ui).endswith("\n")


@pytest.mark.parametrize("waiting", [False, True])
def test_words_not_sent_need_no_line_editor_or_console(
    ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch, waiting: bool
) -> None:
    # Without a console nothing is typed. With keys already waiting, such as
    # a next message typed ahead, the words would go in after them, and the
    # read back would take the keys instead.
    reads: list[str] = []
    typed: list[str] = []

    def read(prompt: str = "") -> str:
        reads.append(prompt)
        return "n"

    def type_in(text: str) -> bool:
        typed.append(text)
        return False  # no console

    monkeypatch.setattr("builtins.input", read)
    monkeypatch.delitem(sys.modules, "readline", raising=False)
    monkeypatch.setattr(cli, "console_key_waiting", lambda: waiting)
    monkeypatch.setattr(cli, "type_into_console", type_in)
    assert ui.send_heard("Turn off the lights.") is False
    assert typed == ([] if waiting else ["Turn off the lights.\r"])
    assert reads == ["Send it? [Enter] yes / [n]o: "]  # nothing waits to be read
    assert "Up" not in output(ui)


def test_a_console_line_holds_no_keys() -> None:
    # A newline would be Enter, and an escape would clear the line.
    line = cli.console_line("Turn off\tthe \x1b[2Jlights.\r\n Now\u200b 😀 ")
    assert line == "Turn off the [2Jlights. Now 😀"


def test_nothing_is_typed_without_a_console(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("piped\n"))
    assert cli.type_into_console("Turn off the lights.\r") is False
    if sys.platform == "win32":
        read, write = os.pipe()
        os.close(write)
        with os.fdopen(read) as pipe:
            monkeypatch.setattr(sys, "stdin", pipe)
            assert cli.type_into_console("Turn off the lights.\r") is False


HEARD_SCRIPT = r"""
import ctypes, json, msvcrt, os, sys
from ctypes import wintypes

from hearth import cli


class Key(ctypes.Structure):
    _fields_ = [("down", wintypes.BOOL), ("repeat", wintypes.WORD),
                ("vk", wintypes.WORD), ("scan", wintypes.WORD),
                ("char", wintypes.WCHAR), ("state", wintypes.DWORD)]


class Record(ctypes.Structure):
    _fields_ = [("type", wintypes.WORD), ("key", Key)]


UP = 0x26


def press(*keys):
    # Keys typed into this process's console: characters, or Up.
    records = []
    for key in keys:
        if key == UP:
            vk, char, state = UP, "\0", 0x100  # an arrow is an enhanced key
        else:
            vk = 0x0D if key == "\r" else ctypes.windll.user32.VkKeyScanW(ord(key)) & 0xFF
            char, state = key, 0
        for down in (True, False):
            records.append(Record(1, Key(down, 1, vk, 0, char, state)))
    written = wintypes.DWORD()
    array = (Record * len(records))(*records)
    assert ctypes.windll.kernel32.WriteConsoleInputW(
        wintypes.HANDLE(msvcrt.get_osfhandle(0)), array, len(records),
        ctypes.byref(written),
    ), ctypes.WinError()


# Started with a console of its own and pipes for its standard handles:
# read from the console, as Hearth does in one.
os.dup2(os.open("CONIN$", os.O_RDWR), 0)
os.dup2(os.open("CONOUT$", os.O_RDWR), 1)
sys.stdin = open(0, "r", closefd=False, encoding="utf-8")
sys.stdout = open(1, "w", closefd=False, encoding="utf-8")

# Each line's keys are in the console before it is read, in the order a
# person would press them, so nothing depends on timing.
ui = cli.TerminalUI(color=False)
press("n", "\r")  # not sent
sent = ui.send_heard("Turn of the lights 😀.")
press(UP, "\r")  # brought back at the prompt, and sent
messages = [cli.read_message("> ", "... ")]
# Words typed in, and thrown away as after a Ctrl-C: the prompt doesn't get them.
assert cli.type_into_console("left over\r")
cli.clear_console_input()
press("\x1a", "\r")  # Ctrl-Z: the input ends
try:
    messages.append(cli.read_message("> ", "... "))
except EOFError:
    pass
with open(sys.argv[1], "w", encoding="utf-8") as out:
    json.dump([sent, messages], out)
"""


@pytest.mark.skipif(sys.platform != "win32", reason="needs the Windows console")
def test_up_brings_back_words_not_sent_in_the_windows_console(tmp_path: Path) -> None:
    # The console keeps the words it reads back in its own history (#168).
    script = tmp_path / "heard.py"
    script.write_text(HEARD_SCRIPT, encoding="utf-8")
    result = tmp_path / "messages.json"
    child = subprocess.run(
        [sys.executable, str(script), str(result)],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert child.returncode == 0, child.stderr
    assert json.loads(result.read_text(encoding="utf-8")) == [
        False,
        [["Turn of the lights 😀.", True]],
    ]


@pytest.mark.parametrize(
    ("answer", "agreed"),
    [("y", True), ("yes", True), ("", False), ("n", False), (EOFError(), False)],
)
def test_agree_takes_only_a_yes(
    ui: cli.TerminalUI, monkeypatch: pytest.MonkeyPatch, answer: Any, agreed: bool
) -> None:
    asked: list[str] = []

    def read(prompt: str = "") -> str:
        asked.append(prompt)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr("builtins.input", read)
    assert ui.agree("Download them now?") is agreed
    assert asked == ["Download them now? [y]es / [n]o: "]


PY315 = "Listening needs onnxruntime, which has no build for Python 3.15 yet"


@pytest.mark.parametrize(
    ("hint", "extra", "line"),
    [
        (None, "voice installed", "Voice: report for"),
        (voice.INSTALL_HINT, "voice not installed", None),
        # Installed, but it can't run: the doctor says why.
        (PY315, "voice unavailable", f"Voice: {PY315}."),
        (voice.OLD_PROCESSOR_HINT, "voice unavailable", "Voice: Voice's speech needs"),
    ],
)
def test_doctor_says_whether_voice_is_installed(
    settings: Settings,
    ui: cli.TerminalUI,
    monkeypatch: pytest.MonkeyPatch,
    hint: str | None,
    extra: str,
    line: str | None,
) -> None:
    monkeypatch.setattr(voice, "problem", lambda: hint)
    monkeypatch.setattr(voice, "report", lambda home: f"Voice: report for {home}.")
    cli.doctor_mcp(settings, ui)
    text = output(ui)
    assert f", {extra}\n" in text
    if line is None:
        assert "Voice:" not in text
    else:
        assert line in text and text.count("Voice:") == 1


# -- the calls into the extra's packages, with stand-ins for them


def test_sounddevice_is_imported_when_it_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("sounddevice")
    monkeypatch.setitem(sys.modules, "sounddevice", module)
    monkeypatch.setattr(voice, "_sounddevice_error", None)
    assert LOAD_SOUNDDEVICE() is module


def switch_at_import(
    monkeypatch: pytest.MonkeyPatch, switch: str, *modules: str
) -> dict[str, str | None]:
    """The environment variable `switch` as each of `modules` is first
    imported: the libraries read their telemetry switches then, not later."""
    seen: dict[str, str | None] = {}
    real = builtins.__import__

    def fake(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in modules:
            seen.setdefault(name, os.environ.get(switch))
        return real(name, *args, **kwargs)

    monkeypatch.setenv(switch, "")  # so that it is put back as it was
    monkeypatch.delenv(switch)
    monkeypatch.setattr(builtins, "__import__", fake)
    return seen


def test_download_uses_hugging_face_without_its_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched: list[str] = []
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda repo, path, **kw: fetched.append(path)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    seen = switch_at_import(monkeypatch, "HF_HUB_DISABLE_TELEMETRY", "huggingface_hub")
    voice.download(tmp_path)
    assert len(fetched) == 9
    assert seen == {"huggingface_hub": "1"}


def test_the_listener_loads_parakeet_int8_from_its_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []

    class Model:
        def recognize(self, recorded: Any, sample_rate: int) -> str:
            calls.append(("recognize", sample_rate))
            return "  Turn off\x1b the   lights. \n"

    def load_model(*args: Any, **kwargs: Any) -> Model:
        calls.append(("load", args, kwargs))
        return Model()

    asr = types.ModuleType("onnx_asr")
    asr.load_model = load_model  # type: ignore[attr-defined]
    runtime = types.ModuleType("onnxruntime")
    runtime.disable_telemetry_events = lambda: calls.append("no telemetry")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnx_asr", asr)
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    seen = switch_at_import(
        monkeypatch, "ORT_DISABLE_TELEMETRY", "onnx_asr", "onnxruntime"
    )
    listener = voice.Listener.load(tmp_path)
    assert seen == {"onnx_asr": "1", "onnxruntime": "1"}
    assert calls == [
        "no telemetry",
        (
            "load",
            ("nemo-parakeet-tdt-0.6b-v2", str(tmp_path)),
            {"quantization": "int8"},
        ),
    ]
    assert listener.hear(speech(1.0)) == "Turn off the lights."
    assert calls[-1] == ("recognize", 16_000)


def test_the_speaker_loads_phonon_with_juniper_and_warms_it_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []

    class TTS:
        sample_rate = 24_000

        def __init__(self, *a: Any, **kw: Any) -> None:
            calls.append(("load", a, kw))

        def add_voice(self, name: str, path: str) -> None:
            calls.append(("voice", name, path))

        def synth(self, text: str, voice: str) -> None:
            calls.append(("synth", text, voice))

    ptts = types.ModuleType("ptts")
    ptts.TTS = TTS  # type: ignore[attr-defined]
    ptts.set_num_threads = lambda n: calls.append(("threads", n))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ptts", ptts)
    monkeypatch.setattr(os, "cpu_count", lambda: 20)
    speaker = voice.Speaker.load(tmp_path / "phonon", tmp_path / "juniper", FakeSd())
    assert calls == [
        ("threads", 4),  # before loading: it sizes a pool made once
        ("load", (str(tmp_path / "phonon"),), {"lang": "en", "quant": "q8_0"}),
        ("voice", "Juniper", str(tmp_path / "juniper")),
        ("synth", "Hi.", "Juniper"),
    ]
    assert isinstance(speaker.tts, TTS)


def test_the_models_load_from_their_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folders: list[Path] = []
    monkeypatch.setattr(voice.Listener, "load", lambda folder: folders.append(folder))
    monkeypatch.setattr(
        voice.Speaker, "load", lambda folder, file, sd: folders.extend([folder, file])
    )
    voice._load(tmp_path, FakeSd())
    assert folders == [
        voice.LISTENING.folder(tmp_path),
        voice.SPEAKING.folder(tmp_path),
        voice.VOICES.folder(tmp_path) / voice.VOICE_FILE,
    ]


def test_ctrl_c_while_loading_leaves_voice_off(
    tmp_path: Path, with_extra: FakeSd
) -> None:
    got_all(tmp_path)

    def load(home: Path, sd: Any) -> Any:
        raise KeyboardInterrupt

    ui = FakeUI()
    assert voice.start(tmp_path, ui, load=load) is None
    assert ui.said[-1] == "Voice is off."


def test_ctrl_c_while_recording_sends_nothing() -> None:
    def enter() -> None:
        raise KeyboardInterrupt

    talk, sd, ui = make_voice(enter=enter)
    assert talk.listen() is None
    assert ui.said[-1] == "Cancelled." and ui.heard == []


def test_a_microphone_that_wont_start_is_a_device_error() -> None:
    sd = FakeSd()

    def start() -> None:
        raise PortAudioError("Device unavailable", -9985)

    stream = sd.InputStream(samplerate=16_000, callback=None)
    stream.start = start  # type: ignore[method-assign]
    with pytest.raises(
        audio.DeviceError, match="Can't use the microphone: .*unavailable"
    ):
        audio.start_stream(sd, stream, "microphone")
