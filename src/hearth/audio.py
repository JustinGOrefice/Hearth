"""Recording from the microphone and playing to the speakers, for voice (#168).

This needs numpy and sounddevice, from the voice extra, and voice.py imports
it only once they are found. Every function takes the sounddevice module as
`sd`, so the tests hand in a stand-in and need no audio hardware.
"""

from __future__ import annotations

import contextlib
import queue
import signal
import threading
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

SAMPLE_RATE = 16_000  # what Parakeet takes
# PortAudio's paInvalidSampleRate. WASAPI refuses any rate but the device's
# own; MME and DirectSound, Windows' default, take 16 and 24 kHz.
INVALID_SAMPLE_RATE = -9997
# Below this a block is digital silence, not a quiet room: a quiet room on the
# laptop was -65 dBFS.
SILENCE = 10 ** (-85 / 20)
# Seconds. On Windows with Python 3.13, Ctrl-C does not wake a wait without
# a timeout until it ends (python-sounddevice#469), so waits are short.
WAIT = 0.05


class DeviceError(Exception):
    """The microphone or the speakers would not open."""


@contextlib.contextmanager
def ctrl_c_held() -> Iterator[None]:
    """Ctrl-C held back until the block ends, and raised then. PortAudio opens
    a stream in one C call, and a KeyboardInterrupt raised as it returns would
    lose the stream it opened: sounddevice closes one only when told to. Only
    Python's own handler is replaced, and only on the main thread, the one
    that takes signals."""
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGINT) is not signal.default_int_handler
    ):
        yield
        return
    pressed: list[int] = []
    signal.signal(signal.SIGINT, lambda signum, frame: pressed.append(signum))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    if pressed:
        raise KeyboardInterrupt


def open_stream(
    sd: Any, kind: str, rate: float, callback: Callable[..., None], **extra: Any
) -> Any:
    """A mono float32 stream at `rate`, or at the device's own rate if it
    refuses that one. kind: "input" or "output"."""
    stream = sd.InputStream if kind == "input" else sd.OutputStream
    settings = {"channels": 1, "dtype": "float32", "callback": callback, **extra}
    what = "microphone" if kind == "input" else "speakers"
    try:
        try:
            return stream(samplerate=rate, **settings)
        except sd.PortAudioError as exc:
            if len(exc.args) < 2 or exc.args[1] != INVALID_SAMPLE_RATE:
                raise
        own = sd.query_devices(kind=kind)["default_samplerate"]
        return stream(samplerate=own, **settings)
    except (sd.PortAudioError, ValueError) as exc:  # none there, or a bad name
        raise DeviceError(f"Can't open the {what}: {exc}") from exc


def start_stream(sd: Any, stream: Any, what: str) -> None:
    try:
        stream.start()
    except sd.PortAudioError as exc:  # taken by another program, say
        raise DeviceError(f"Can't use the {what}: {exc}") from exc


def resample(audio: np.ndarray, rate: float, to: float) -> np.ndarray:
    """`audio` at `rate`, made `to`. Down, it is first cut below the new
    rate's half, so that nothing above it folds back as noise."""
    if rate == to or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    if to < rate:
        taps = np.arange(-64, 65)
        cutoff = 0.475 * to / rate  # in cycles a sample
        kernel = 2 * cutoff * np.sinc(2 * cutoff * taps) * np.hamming(taps.size)
        audio = np.convolve(audio, kernel / kernel.sum(), mode="same")
    times = np.arange(int(audio.size * to / rate)) * (rate / to)
    return np.interp(times, np.arange(audio.size), audio).astype(np.float32)


class Recording:
    """Mono blocks from a microphone's stream, up to `limit` frames.

    Blocks before the first with sound are left out. A microphone that was
    idle gives about 0.36 s of digital silence first, measured on the
    laptop's MME, WASAPI and DirectSound devices and in WSL after 12 s idle,
    and saying "Listening" before it ended lost the first word.
    """

    def __init__(self) -> None:
        self.blocks: list[np.ndarray] = []
        self.frames = 0
        self.limit = 0
        self.full = threading.Event()
        self.live = threading.Event()

    def callback(self, indata: np.ndarray, frames: int, time: Any, status: Any) -> None:
        # On PortAudio's thread, which reuses indata once this returns.
        if not self.live.is_set():
            if (
                float(np.sqrt(np.mean(np.square(indata[:, 0], dtype=np.float64))))
                < SILENCE
            ):
                return
            self.live.set()
        if self.frames >= self.limit:
            self.full.set()
            return
        self.blocks.append(indata[:, 0].copy())
        self.frames += frames

    def audio(self) -> np.ndarray:
        if not self.blocks:
            return np.zeros(0, np.float32)
        return np.concatenate(self.blocks)[: self.limit]


def record(
    sd: Any,
    wait_for_enter: Callable[[], object],
    say: Callable[[str], None],
    *,
    longest: float = 60.0,
    warmup: float = 1.0,
) -> np.ndarray | None:
    """Record until Enter: 16 kHz mono float32, or None when Ctrl-C (or the
    end of input) cancels it.

    "Listening" is said once the microphone gives sound, or after `warmup`
    seconds, so that the first word is kept. Empty when the microphone gave
    only digital silence, as a muted one does.
    """
    recording = Recording()
    stream: Any = None
    try:
        with ctrl_c_held():
            stream = open_stream(sd, "input", SAMPLE_RATE, recording.callback)
        recording.limit = int(longest * stream.samplerate)
        start_stream(sd, stream, "microphone")
        try:
            for _ in range(max(1, round(warmup / WAIT))):
                if recording.live.wait(WAIT):
                    break
            say("Listening. Enter stops it, Ctrl-C cancels.")
            wait_for_enter()
        except (KeyboardInterrupt, EOFError):
            stream.abort()  # drops what is still buffered, unlike stop()
            say("Cancelled.")
            return None
        stream.stop()  # keeps the blocks already recorded
    finally:
        if stream is not None:
            stream.close()
    if recording.full.is_set():
        say(f"Only the first {longest:g} seconds were kept.")
    return resample(recording.audio(), stream.samplerate, SAMPLE_RATE)


class Player:
    """Plays mono float32 chunks as they are pushed, from PortAudio's thread,
    so a reply can be heard while the rest of it is still being made."""

    def __init__(self, sd: Any, rate: int) -> None:
        self._chunks: queue.SimpleQueue[np.ndarray | None] = queue.SimpleQueue()
        self._pending = np.zeros(0, np.float32)
        self._ended = False
        self._callback_stop = sd.CallbackStop
        self._sd = sd
        self.done = threading.Event()
        self.made_at = rate
        self.stream = open_stream(
            sd, "output", rate, self._callback, finished_callback=self.done.set
        )

    def _callback(
        self, outdata: np.ndarray, frames: int, time: Any, status: Any
    ) -> None:
        while self._pending.size < frames and not self._ended:
            try:
                chunk = self._chunks.get_nowait()
            except queue.Empty:
                break  # the next chunk is still being made: silence till it comes
            if chunk is None:
                self._ended = True
            else:
                self._pending = np.concatenate([self._pending, chunk])
        played = min(frames, self._pending.size)
        outdata[:played, 0] = self._pending[:played]
        outdata[played:, 0] = 0
        self._pending = self._pending[played:]
        if self._ended and not self._pending.size:
            raise self._callback_stop  # this block still plays, then it ends

    def start(self) -> None:
        start_stream(self._sd, self.stream, "speakers")

    def push(self, chunk: Any) -> None:
        audio = np.asarray(chunk, np.float32).reshape(-1)
        self._chunks.put(resample(audio, self.made_at, self.stream.samplerate))

    def end(self) -> None:
        """No more chunks: it stops once those pushed have played."""
        self._chunks.put(None)

    def stop(self) -> None:
        """Stop at once, and let the device go, even when Ctrl-C comes while
        it stops. Safe to call more than once."""
        try:
            self.stream.abort()
        finally:
            self.done.set()  # the speech thread stops making the rest
            self.stream.close()
