"""Push-to-talk voice in the chat (#168): speech in and out, on the CPU.

With voice on, Enter on an empty line starts recording and Enter again stops
it. Parakeet TDT 0.6B v2, through onnx-asr, turns the recording into text,
which is shown, and sent only when the user says so. Phonon 31m, through
ptts, reads each reply aloud while the user can already type or talk again;
pressing Enter or Ctrl-C at the prompt stops it.

The models are downloaded once, after asking, into Hearth's own folder, and
load from there without the network. Nothing here imports the voice extra at
module level, so the rest of Hearth runs without it; audio.py, which needs
numpy, is imported only once the extra is found.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from .config import is_wsl

if TYPE_CHECKING:
    import numpy as np

    from .audio import Player

# The modules of the voice extra.
MODULES = ("sounddevice", "ptts", "onnx_asr")

# Like mcp_config.INSTALL_HINT, these have no final full stop: callers add it.
INSTALL_HINT = (
    "Voice needs the voice extra: in Hearth's folder, run `uv sync --extra voice`, "
    "or `uv sync --extra all` to keep the other extras too"
)
PORTAUDIO_HINT = (
    "Voice needs the PortAudio library. On Debian or Ubuntu: "
    "`sudo apt install libportaudio2`"
)
WSL_PACKAGES = "pulseaudio-utils libportaudio2 libasound2-plugins"
WSL_HINT = (
    "In WSL, voice reaches the microphone and speakers through WSLg, which needs "
    f"`sudo apt install {WSL_PACKAGES}`. If those are installed, run "
    "`wsl --shutdown` in PowerShell and open WSL again, or run Hearth in Windows"
)


class VoiceError(Exception):
    """Voice can't go on; the message says why, and what to do about it."""


class VoiceUI(Protocol):
    """What voice needs of the terminal (cli.TerminalUI)."""

    def info(self, text: str) -> None: ...

    def warn(self, text: str) -> None: ...

    def error(self, text: str) -> None: ...

    def agree(self, question: str) -> bool: ...

    def send_heard(self, text: str) -> bool: ...


def problem(python: tuple[int, ...] = sys.version_info[:2]) -> str | None:
    """What to install for voice, or None when the extra is there. It looks
    for the packages without importing them."""
    missing = [name for name in MODULES if importlib.util.find_spec(name) is None]
    if not missing:
        return None
    if missing == ["onnx_asr"] and python >= (3, 15):
        # The extra leaves onnx-asr out there (pyproject.toml).
        return (
            "Listening needs onnxruntime, which has no build for Python "
            f"{python[0]}.{python[1]} yet: run Hearth with Python 3.13 or 3.14"
        )
    return INSTALL_HINT


# A failed import of sounddevice is kept: each retry would leave another copy
# of the module behind (python-sounddevice#658).
_sounddevice_error: VoiceError | None = None


def load_sounddevice() -> Any:
    """The sounddevice module, or VoiceError saying what to install."""
    global _sounddevice_error
    if _sounddevice_error is not None:
        raise _sounddevice_error
    try:
        import sounddevice
    except ImportError:
        _sounddevice_error = VoiceError(INSTALL_HINT)
    except OSError:  # Linux's "PortAudio library not found": no libportaudio2
        _sounddevice_error = VoiceError(WSL_HINT if is_wsl() else PORTAUDIO_HINT)
    except Exception as exc:  # noqa: BLE001 - sounddevice.PortAudioError, from Pa_Initialize
        _sounddevice_error = VoiceError(f"PortAudio would not start: {exc}")
    else:
        return sounddevice
    raise _sounddevice_error


# -- the models


@dataclass(frozen=True)
class Download:
    """Files of one Hugging Face repository, at a pinned commit."""

    repo: str
    revision: str
    files: tuple[tuple[str, int], ...]  # each file's path in it, and its bytes

    def folder(self, home: Path) -> Path:
        # The commit is in the name, so that pinning a newer one downloads it.
        return home / "voice" / f"{self.repo.rsplit('/', 1)[1]}-{self.revision[:8]}"

    def missing(self, home: Path) -> list[tuple[str, int]]:
        # A file is moved into place only once it is whole.
        folder = self.folder(home)
        return [
            (path, size) for path, size in self.files if not (folder / path).is_file()
        ]


# Both repositories change often (#168): Parakeet's ONNX export moved six
# times in December 2026. These are the commits Hearth was tried with.
LISTENING = Download(
    "istupakov/parakeet-tdt-0.6b-v2-onnx",
    "13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45",
    (
        ("config.json", 221),
        ("vocab.txt", 9_384),
        ("decoder_joint-model.int8.onnx", 9_716_793),
        ("encoder-model.int8.onnx", 636_386_400),
    ),
)
SPEAKING = Download(
    "gradium/phonon-31m-en",
    "92741c5b07d085ff840e26fea8ce43110b87852f",
    (
        ("config.json", 4_634),
        ("tokenizer.json", 277_967),
        ("default-voice.safetensors", 256_136),
        ("model.q8.gguf", 64_512_352),
    ),
)
VOICE_NAME = "Juniper"
VOICE_FILE = "voices/NIWIOv5vTi5eRMj8.safetensors"  # Juniper's, in the catalog
VOICES = Download(
    "gradium/phonon-voices",
    "48cc4f312168a83651a71485b58640f09ad4bc36",
    ((VOICE_FILE, 256_136),),
)
DOWNLOADS = (LISTENING, SPEAKING, VOICES)


def missing_bytes(home: Path) -> int:
    return sum(size for model in DOWNLOADS for _, size in model.missing(home))


def megabytes(size: int) -> str:
    return f"{max(1, round(size / 1e6)):,} MB"


def download(home: Path, fetch: Callable[..., object] | None = None) -> None:
    """Fetch the model files that are missing, with Hugging Face's own
    progress bars. A file cut off part way is downloaded again from its start.
    fetch: huggingface_hub.hf_hub_download, or a stand-in."""
    if fetch is None:
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        from huggingface_hub import hf_hub_download

        fetch = hf_hub_download
    for model in DOWNLOADS:
        for path, _ in model.missing(home):
            # token=False: the files are public, so a token saved for other
            # programs is not sent.
            fetch(
                model.repo,
                path,
                revision=model.revision,
                local_dir=model.folder(home),
                token=False,
            )


class Listener:
    """Parakeet TDT 0.6B v2 (English): 16 kHz speech in, text out."""

    def __init__(self, model: Any) -> None:
        self.model = model

    @classmethod
    def load(cls, folder: Path) -> Listener:
        # onnxruntime's Linux build sends usage data to Microsoft unless this
        # is set before it loads.
        os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
        import onnx_asr
        import onnxruntime

        onnxruntime.disable_telemetry_events()  # Windows' own event log
        model = onnx_asr.load_model(
            "nemo-parakeet-tdt-0.6b-v2", str(folder), quantization="int8"
        )
        return cls(model)

    def hear(self, audio: np.ndarray) -> str:
        from .audio import SAMPLE_RATE

        text = str(self.model.recognize(audio, sample_rate=SAMPLE_RATE))
        return " ".join("".join(c for c in text if c.isprintable()).split())


class Speaker:
    """Phonon 31m, with the voice Juniper: text in, 24 kHz speech out."""

    def __init__(self, tts: Any, sd: Any) -> None:
        self.tts = tts
        self.sd = sd

    @classmethod
    def load(cls, folder: Path, voice_file: Path, sd: Any) -> Speaker:
        import ptts

        # It uses a thread for each logical core by default, which was
        # slower on the laptop than 4. It has to be set before loading.
        ptts.set_num_threads(min(4, os.cpu_count() or 4))
        tts = ptts.TTS(str(folder), lang="en", quant="q8_0")
        tts.add_voice(VOICE_NAME, str(voice_file))
        # The first reply after loading would come out all at once at its
        # end, not as it is made.
        tts.synth("Hi.", voice=VOICE_NAME)
        return cls(tts, sd)

    def say(self, text: str) -> Speech:
        """Start reading `text` aloud, and return at once. Raises
        audio.DeviceError when the speakers would not open."""
        from .audio import Player

        return Speech(self.tts, Player(self.sd, self.tts.sample_rate), text)


class Speech:
    """One reply being read aloud: made on a thread of its own, and played
    from PortAudio's as it is made."""

    def __init__(self, tts: Any, player: Player, text: str) -> None:
        self.player = player
        self.error: Exception | None = None
        self._thread = threading.Thread(
            target=self._make, args=(tts, text), daemon=True
        )
        player.start()
        self._thread.start()

    def _make(self, tts: Any, text: str) -> None:
        try:
            with tts.stream(text, voice=VOICE_NAME) as audio:
                for chunk in audio:
                    if self.player.done.is_set():
                        break  # stopped: leaving the stream ends it
                    self.player.push(chunk)
        except Exception as exc:  # noqa: BLE001 - said at the next prompt
            self.error = exc
        finally:
            self.player.end()

    def stop(self) -> Exception | None:
        """Stop it, if it still plays; what went wrong making it, if anything."""
        self.player.stop()
        try:
            self._thread.join(0.5)  # it ends at the next chunk, within ms
        except KeyboardInterrupt:
            pass
        return self.error


# -- turning a reply into speech

_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_TABLE_ROW = re.compile(r"^\s*\|")
_RULE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
_HEADING = re.compile(r"^\s*#{1,6}\s+")
_QUOTE = re.compile(r"^\s*(?:>\s?)+")
_ITEM = re.compile(r"^\s*(?:[-*+]|\d{1,3}[.)])\s+(?:\[[ xX]\]\s+)?")
_CODE = re.compile(r"(`+)(.+?)\1")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
# A URL's host, and its path, end before a mark that ends the sentence.
_URL = re.compile(
    r"\b(?:https?://|www\.)([^\s/<>()\"']*[^\s/<>()\"'.,;:!?])"
    r"(?:/[^\s<>()\"']*[^\s<>()\"'.,;:!?]|/)?",
    re.IGNORECASE,
)
_TAG = re.compile(r"</?[A-Za-z][^>\n]*>")
_STRONG = re.compile(r"(\*\*|__|~~)(?=\S)(.+?)(?<=\S)\1")
_EMPHASIS = re.compile(
    r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])|(?<![\w_])_(?=\S)(.+?)(?<=\S)_(?![\w_])"
)
# Said when code or a table was left out, which only the screen can show.
REST_ON_SCREEN = "The rest is on the screen."
ALL_ON_SCREEN = "The answer is on the screen."


def _host(match: re.Match[str]) -> str:
    host = match.group(1)
    return host[4:] if host.lower().startswith("www.") else host


def _prose(text: str) -> str:
    text = _IMAGE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _URL.sub(_host, text)
    text = _TAG.sub("", text)
    text = _STRONG.sub(r"\2", text)
    return _EMPHASIS.sub(lambda m: m.group(1) or m.group(2), text)


def _inline(text: str) -> str:
    """One line's Markdown taken out. Code keeps its text, a file name say,
    but none of the prose's marks are looked for in it."""
    parts, last = [], 0
    for match in _CODE.finditer(text):
        parts += [_prose(text[last : match.start()]), _URL.sub(_host, match.group(2))]
        last = match.end()
    parts.append(_prose(text[last:]))
    joined = "".join(parts).replace("\t", " ")
    return " ".join("".join(c for c in joined if c.isprintable()).split())


def _sentence(words: list[str]) -> str | None:
    text = " ".join(word for word in words if word)
    if not any(c.isalnum() for c in text):
        return None
    # A heading or a list item read on into the next would run together.
    return text if text.rstrip("\"')]*_”’")[-1:] in tuple(".!?:;,…") else text + "."


def speakable(reply: str) -> str:
    """The reply as it is read aloud: its Markdown taken out, and without
    Hearth's own notes, code, tables or URLs. Empty when nothing is left.

    Hearth's notes are the paragraphs in parentheses that agent.py adds,
    such as a turn stopped at its step limit: they say what Hearth did, and
    are on the screen. A URL is read as its host alone.
    """
    kept: list[str] = []
    fence: str | None = None
    left_out = False
    for line in reply.replace("\r\n", "\n").split("\n"):
        if match := _FENCE.match(line):
            if fence is None:
                fence = match.group(1)[0]
            elif match.group(1)[0] == fence:
                fence = None
            left_out = True
            kept.append("")
        elif fence is not None or _TABLE_ROW.match(line):
            left_out = True
            kept.append("")
        else:
            kept.append(line)
    sentences: list[str] = []
    for paragraph in re.split(r"\n\s*\n", "\n".join(kept)):
        stripped = paragraph.strip()
        if stripped.startswith("(") and stripped.endswith(")"):
            continue
        words: list[str] = []
        for line in paragraph.split("\n"):
            if _RULE.match(line):
                continue
            heading = _HEADING.match(line)
            line = _QUOTE.sub("", _HEADING.sub("", line))
            if heading or _ITEM.match(line):
                if sentence := _sentence(words):
                    sentences.append(sentence)
                words = []
            words.append(_inline(_ITEM.sub("", line)))
            if heading:
                if sentence := _sentence(words):
                    sentences.append(sentence)
                words = []
        if sentence := _sentence(words):
            sentences.append(sentence)
    text = " ".join(sentences)
    if left_out:
        return f"{text} {REST_ON_SCREEN}" if text else ALL_ON_SCREEN
    return text


# -- voice in a chat

# Recordings shorter than this are left out: Parakeet made a word, such as
# "Mm." or "Okay.", out of a second or less of silence or noise.
SHORTEST = 0.3  # seconds
SILENT_HINT = (
    "The microphone gave only silence. Is it muted, or is Hearth's terminal "
    "kept from it in the system's privacy settings?"
)


class Voice:
    """Voice in a chat: what is said after Enter, and replies read aloud."""

    def __init__(
        self,
        sd: Any,
        listener: Listener,
        speaker: Speaker,
        ui: VoiceUI,
        wait_for_enter: Callable[[], object] = lambda: input(),
    ) -> None:
        self.sd = sd
        self.listener = listener
        self.speaker = speaker
        self.ui = ui
        self.wait_for_enter = wait_for_enter
        self._speech: Speech | None = None

    def listen(self) -> str | None:
        """Record until Enter, and the words heard once the user says to send
        them; None when there is nothing to send."""
        from . import audio

        self.quiet()
        try:
            recorded = audio.record(self.sd, self.wait_for_enter, self.ui.info)
            if recorded is None:
                return None
            if not recorded.size:
                self.ui.warn(SILENT_HINT)
                return None
            if recorded.size < SHORTEST * audio.SAMPLE_RATE:
                self.ui.info("Heard nothing: that was too short.")
                return None
            text = self.listener.hear(recorded)
        except KeyboardInterrupt:  # before recording began, or after it ended
            self.ui.info("Cancelled.")
            return None
        except audio.DeviceError as exc:
            self.ui.error(f"{exc}. {WSL_HINT}." if is_wsl() else f"{exc}.")
            return None
        except Exception as exc:  # noqa: BLE001 - the chat goes on typed
            self.ui.error(
                f"Couldn't make out the recording: {type(exc).__name__}: {exc}"
            )
            return None
        if not text:
            self.ui.info("Heard nothing.")
            return None
        if self.ui.send_heard(text):
            return text
        self.ui.info("Not sent.")
        return None

    def speak(self, reply: str) -> None:
        """Start reading the reply aloud, and return at once."""
        from .audio import DeviceError

        self.quiet()
        if not (text := speakable(reply)):
            return
        try:
            self._speech = self.speaker.say(text)
        except DeviceError as exc:
            self.ui.warn(f"{exc}. {WSL_HINT}." if is_wsl() else f"{exc}.")

    def quiet(self) -> None:
        """Stop the reply being read aloud, if one is."""
        speech, self._speech = self._speech, None
        if speech is not None and (error := speech.stop()) is not None:
            self.ui.warn(
                f"Couldn't read the reply aloud: {type(error).__name__}: {error}"
            )

    close = quiet


def start(
    home: Path,
    ui: VoiceUI,
    *,
    load: Callable[[Path, Any], tuple[Listener, Speaker]] | None = None,
    fetch: Callable[..., object] | None = None,
) -> Voice | None:
    """Voice, ready to listen and speak; None, having said why, when it
    can't start. The models are downloaded first if the user agrees.

    load and fetch: stand-ins for loading the models and for downloading
    their files, for the tests.
    """
    if hint := problem():
        ui.error(f"{hint}.")
        return None
    try:
        sd = load_sounddevice()
    except VoiceError as exc:
        ui.error(f"{exc}.")
        return None
    if missing := missing_bytes(home):
        ui.info(
            f"Voice needs two models, about {megabytes(missing)}, "
            f"downloaded once from Hugging Face into {home / 'voice'}: Parakeet "
            "TDT 0.6B v2 by NVIDIA to listen, and Phonon 31m by Gradium to "
            "speak. After that, voice works without the network."
        )
        if not ui.agree("Download them now?"):
            ui.info("Voice is off.")
            return None
        try:
            download(home, fetch)
        except KeyboardInterrupt:
            ui.info(
                "Stopped. The files downloaded are kept, and /voice downloads the rest."
            )
            return None
        except Exception as exc:  # noqa: BLE001 - no network, a full disk, ...
            ui.error(f"Couldn't download the voice models: {exc}")
            return None
    ui.info("Loading the voice models...")
    try:
        listener, speaker = (load or _load)(home, sd)
    except KeyboardInterrupt:
        ui.info("Voice is off.")
        return None
    except Exception as exc:  # noqa: BLE001 - a damaged file, say
        ui.error(
            f"Couldn't load the voice models: {type(exc).__name__}: {exc}. "
            f"Removing {home / 'voice'} downloads them again."
        )
        return None
    return Voice(sd, listener, speaker, ui)


def _load(home: Path, sd: Any) -> tuple[Listener, Speaker]:
    listener = Listener.load(LISTENING.folder(home))
    speaker = Speaker.load(SPEAKING.folder(home), VOICES.folder(home) / VOICE_FILE, sd)
    return listener, speaker


def report(home: Path) -> str:
    """For `hearth --doctor`, with the extra installed: the microphone and
    the speakers voice would use, and whether the models are downloaded."""
    try:
        sd = load_sounddevice()
    except VoiceError as exc:
        return f"{exc}."
    found = []
    for kind, what in (("input", "microphone"), ("output", "speakers")):
        try:
            found.append(f"{what} {sd.query_devices(kind=kind)['name']}")
        except Exception:  # noqa: BLE001 - PortAudioError: there is none
            found.append(f"no {what} found")
    if missing := missing_bytes(home):
        found.append(
            f"models not downloaded yet (about {megabytes(missing)}; /voice asks first)"
        )
    else:
        found.append(f"models in {home / 'voice'}")
    line = "Voice: " + ", ".join(found) + "."
    if is_wsl() and any(part.startswith("no ") for part in found):
        line += f" {WSL_HINT}."
    return line
