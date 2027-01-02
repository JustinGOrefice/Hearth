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

import functools
import importlib.util
import os
import platform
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

    def info(self, text: str) -> None:
        """Say something."""

    def warn(self, text: str) -> None:
        """Say what went wrong, while the chat goes on."""

    def error(self, text: str) -> None:
        """Say why something failed."""

    def agree(self, question: str) -> bool:
        """Ask a yes or no question; a yes needs a y."""

    def send_heard(self, text: str) -> bool:
        """Show the words heard, and whether to send them; Enter sends."""


NO_BUILD_HINT = (
    "Voice has no build for this system: onnxruntime, which listening needs, "
    "has builds only for 64-bit Python on Windows, on Linux on x86-64 or 64-bit "
    "ARM (aarch64), and on Macs with Apple silicon"
)
ROSETTA_HINT = (
    "On a Mac with Apple silicon, Hearth needs an arm64 Python, not an x86-64 "
    "one under Rosetta"
)
OLD_PROCESSOR_HINT = (
    "Voice's speech needs a processor with AVX2, FMA and F16C, which this one "
    "lacks: ptts's builds for Windows and Linux use them"
)


def builds_for(system: str, machine: str) -> bool:
    """Whether the extra has builds for this system and processor: where
    onnxruntime has them. pyproject.toml's markers on the extra say the same."""
    if system == "win32":
        return machine != "x86"
    if system == "linux":
        return machine in ("x86_64", "aarch64")
    return system == "darwin" and machine == "arm64"


def cpu_features() -> dict[str, bool]:
    """The processor's features, as numpy found them; empty when this numpy
    keeps them elsewhere."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__
    except ImportError:
        return {}
    return dict(__cpu_features__)


def problem(
    python: tuple[int, ...] = sys.version_info[:2],
    system: tuple[str, str] | None = None,
    sixty_four_bit: bool | None = None,
) -> str | None:
    """What voice needs that is missing, or None when it can start. It looks
    for the packages without importing them, but numpy, once all are there.
    system: sys.platform and platform.machine(), and sixty_four_bit: whether
    this Python is, for the tests."""
    system = system or (sys.platform, platform.machine())
    if sixty_four_bit is None:
        # A 32-bit Python on a 64-bit system, which the markers can't tell.
        sixty_four_bit = sys.maxsize > 2**32
    if not (builds_for(*system) and sixty_four_bit):
        if system == ("darwin", "x86_64"):
            return f"{NO_BUILD_HINT}. {ROSETTA_HINT}"
        return NO_BUILD_HINT
    missing = [name for name in MODULES if importlib.util.find_spec(name) is None]
    if missing == ["onnx_asr"] and python >= (3, 15):
        # The extra leaves onnx-asr out there (pyproject.toml).
        return (
            "Listening needs onnxruntime, which has no build for Python "
            f"{python[0]}.{python[1]} yet: run Hearth with Python 3.13 or 3.14"
        )
    if missing:
        return INSTALL_HINT
    # Loading ptts on a processor without these would end Hearth, not raise.
    if system[1].lower() in ("x86_64", "amd64"):
        try:
            features = cpu_features()
        except RuntimeError:  # numpy itself needs more of it than this has
            return OLD_PROCESSOR_HINT
        if not all(features.get(name, True) for name in ("AVX2", "FMA3", "F16C")):
            return OLD_PROCESSOR_HINT
    return None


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
        audio.DeviceError when the speakers would not open, and
        KeyboardInterrupt, once they are let go, for Ctrl-C as they opened."""
        from .audio import Player, ctrl_c_held

        made: list[Speech] = []
        try:
            with ctrl_c_held():
                made.append(
                    Speech(self.tts, Player(self.sd, self.tts.sample_rate), text)
                )
        except KeyboardInterrupt:
            for speech in made:  # it started before Ctrl-C was acted on
                speech.stop()
            raise
        return made[0]


class Speech:
    """One reply being read aloud: made on a thread of its own, and played
    from PortAudio's as it is made."""

    def __init__(self, tts: Any, player: Player, text: str) -> None:
        self.player = player
        self.error: Exception | None = None
        self._thread = threading.Thread(
            target=self._make, args=(tts, text), daemon=True
        )
        try:
            player.start()
            self._thread.start()
        except BaseException:
            # Speakers that open but won't start: sounddevice closes a
            # stream only when told to.
            player.stop()
            raise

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
            pass  # pressed again: the player has stopped, so the thread ends
        return self.error


# -- turning a reply into speech

_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_TABLE_ROW = re.compile(r"^\s*\|")
# A thematic break, or the line of "=" or "-" under a heading.
_RULE = re.compile(r"^\s*(?:([-*_])(?:\s*\1){2,}|=+|-+)\s*$")
_HEADING = re.compile(r"^\s*#{1,6}(?:\s+|$)")
_CLOSING_HASHES = re.compile(r"(?:^|\s+)#+\s*$")
_QUOTE = re.compile(r"^\s*(?:>\s?)+")
_ITEM = re.compile(r"^\s*(?:[-*+]|\d{1,3}[.)])\s+(?:\[[ xX]\]\s+)?")
_CODE = re.compile(r"(`+)(.+?)\1")
# A link's target may hold a pair of parentheses, as Wikipedia's do.
_TARGET = r"\((?:[^()\n]|\([^()\n]*\))*\)"
_IMAGE = re.compile(r"!\[[^\]]*\]" + _TARGET)
_LINK = re.compile(r"\[([^\]]+)\]" + _TARGET)
# A URL's host, and its path, end before a mark that ends the sentence.
_URL = re.compile(
    r"\b(?:https?://|www\.)([^\s/<>()\"']*[^\s/<>()\"'.,;:!?])"
    r"(?:/[^\s<>()\"']*[^\s<>()\"'.,;:!?]|/)?",
    re.IGNORECASE,
)
# An HTML comment, on one line or over several of a paragraph, as Markdown
# hides it. Group 1 is code within a line, which is kept as it is: a "<!--"
# there is a comment's mark that the reply talks about.
_COMMENT = re.compile(r"(`+)[^\n]+?\1|<!--(?:(?!\n[ \t]*\n)[\s\S])*?--!?>")
# In angle brackets, an autolink or an email address is read. Any other tag
# goes, such as a </think> the model left in its reply.
_AUTOLINK = re.compile(r"<((?:https?://|www\.)[^\s<>]+)>", re.IGNORECASE)
_EMAIL = re.compile(r"<([^\s<>@]+@[^\s<>@]+)>")
# Within a word, the marks of text style go without a trace; any other tag
# parts what is either side of it, as <br> does.
_STYLE_TAG = re.compile(
    r"</?(?:a|abbr|b|cite|code|del|em|font|i|ins|kbd|mark|q|s|samp|small"
    r"|span|strike|strong|sub|sup|u|var)\b[^<>\n]*>",
    re.IGNORECASE,
)
_TAG = re.compile(r"</?[A-Za-z][^<>\n]*>")
# 6:00–7:00 PM, 1:30 PM – 2:30 PM: ptts drops the dash, and with it the
# "to". Group 1 keeps an AM or PM before the dash.
_RANGE = re.compile(r"(?<=\d)((?:\s*[AaPp]\.?[Mm]\.?)?)\s*[–—]\s*(?=\d)")
_STRONG = re.compile(r"(\*\*|__|~~)(?=\S)(.+?)(?<=\S)\1")
_EMPHASIS = re.compile(
    r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])|(?<![\w_])_(?=\S)(.+?)(?<=\S)_(?![\w_])"
)
# Said when code, a table or Hearth's note was left out, which only the
# screen shows.
REST_ON_SCREEN = "The rest is on the screen."
ALL_ON_SCREEN = "The reply is on the screen."


@functools.cache
def _note_starts() -> tuple[str, ...]:
    """How each of Hearth's notes begins: the first sentence of agent.py's *_NOTE
    texts, up to the first of what is filled in. The next one can change
    (Agent._closing_note)."""
    from . import agent

    return tuple(
        value.split("{", 1)[0].split(". ", 1)[0]
        for name, value in vars(agent).items()
        if name.endswith("_NOTE") and isinstance(value, str) and value.startswith("(")
    )


def _wrapped(text: str) -> bool:
    """Whether the parentheses that begin and end text are one pair."""
    depth = 0
    for i, c in enumerate(text):
        depth += (c == "(") - (c == ")")
        if depth == 0:
            return i == len(text) - 1
    return False


def _host(match: re.Match[str]) -> str:
    host = match.group(1)
    return host[4:] if host.lower().startswith("www.") else host


def _uncommented(match: re.Match[str]) -> str:
    if match.group(1):  # code
        return match.group()
    # One over several lines still ends its line, as it did.
    return "\n" if "\n" in match.group() else ""


def _prose(text: str) -> str:
    text = _IMAGE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _EMAIL.sub(r"\1", _AUTOLINK.sub(r"\1", text))
    text = _TAG.sub(" ", _STYLE_TAG.sub("", text))
    text = _URL.sub(_host, text)
    text = _RANGE.sub(lambda match: f"{match.group(1)} to ", text)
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
    # A no-break space is not printable, but it parts words all the same.
    joined = "".join(
        c if c.isprintable() else " " if c.isspace() else "" for c in "".join(parts)
    )
    return " ".join(joined.split())


def _sentence(words: list[str]) -> str | None:
    text = " ".join(word for word in words if word)
    if not any(c.isalnum() for c in text):
        return None
    # A heading or a list item read on into the next would run together.
    return text if text.rstrip("\"')]*_”’")[-1:] in tuple(".!?:;,…") else text + "."


def speakable(reply: str) -> str:
    """The reply as it is read aloud: its Markdown taken out, and without
    Hearth's own notes, code blocks, tables or URLs. Empty when nothing is
    left.

    Hearth's notes are the paragraphs that agent.py adds in parentheses,
    such as a turn stopped at its step limit: they say what Hearth did, and
    are on the screen. A paragraph in parentheses the model wrote is read.
    Code in a line is read, a file name say. A URL is read as its host alone.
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

    def end_sentence(words: list[str]) -> list[str]:
        if sentence := _sentence(words):
            sentences.append(sentence)
        return []

    # Comments only once code blocks and tables are left out, so that one
    # can't pair with an arrow ("-->") in them.
    prose = _COMMENT.sub(_uncommented, "\n".join(kept))
    for paragraph in re.split(r"\n\s*\n", prose):
        paragraph = paragraph.strip()
        if paragraph.startswith(_note_starts()):
            left_out = True
            continue
        if paragraph.startswith("(") and _wrapped(paragraph):
            paragraph = paragraph[1:-1]
        words: list[str] = []
        for line in paragraph.split("\n"):
            if _RULE.match(line):  # under a heading, it ends it
                words = end_sentence(words)
                continue
            # Two spaces or a backslash at a line's end break the line, as
            # between "Subject: ..." and "From: ...".
            hard = line.endswith(("  ", "\\"))
            line = line.removesuffix("\\")
            heading = _HEADING.match(line)
            if heading:
                line = _CLOSING_HASHES.sub("", _HEADING.sub("", line))
            line = _QUOTE.sub("", line)
            if heading or _ITEM.match(line):
                words = end_sentence(words)
            words.append(_inline(_ITEM.sub("", line)))
            if heading or hard:
                words = end_sentence(words)
        end_sentence(words)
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
        wait_for_enter: Callable[[], object] = input,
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
        except KeyboardInterrupt:
            # Pressed as the speakers opened, to stop the reading: it is not
            # read, and Speaker.say has let them go.
            pass
        except DeviceError as exc:
            self.ui.warn(f"{exc}. {WSL_HINT}." if is_wsl() else f"{exc}.")

    def quiet(self) -> None:
        """Stop the reply being read aloud, if one is."""
        speech, self._speech = self._speech, None
        if speech is None:
            return
        try:
            error = speech.stop()
        except KeyboardInterrupt:
            return  # Ctrl-C again while it stopped: Player.stop still ended it
        if error is not None:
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
