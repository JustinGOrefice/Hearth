> **Tried by one person, on one laptop.** On 2026-12-24 someone talked to
> Hearth through a Ryzen AI laptop's own microphone and speakers, in Windows
> (#168). It heard what they said, once "Listening" showed, and read the
> replies aloud. Before this code, a trial of the same two models on a desktop,
> in WSL2, heard all 20 commands one person read into its microphone. See
> [Not checked](#not-checked). Please correct the page when you use it.

Hearth can listen, and read its replies aloud. With voice on, press Enter on an
empty line, say what you want, and press Enter again. Hearth shows the words it
heard, and sends them when you press Enter once more. The reply is read aloud
while it shows on the screen.

Both models run on your own computer, on the CPU: nothing you say leaves it.
They are downloaded once, after Hearth asks.

## Installing

Voice needs an optional extra. In Hearth's folder:

```bash
uv sync --extra voice    # or --extra all, for every optional extra
```

`uv sync` installs only the extras it is given, so `--extra voice` alone
removes the others you had.

Voice runs where onnxruntime, which the model that listens runs on, has a
build. What else each system needs:

- **64-bit Windows:** nothing. The sound library, PortAudio, comes with the
  extra. Voice needs a 64-bit Python, as uv installed on the laptop. On
  32-bit Windows the extra installs nothing. A 32-bit Python on 64-bit
  Windows has no build either, and there `uv sync --extra voice` and
  `--extra all` fail: use `uv sync --extra documents --extra mcp` for the
  other extras.
- **macOS 14 or later, on Apple silicon:** nothing, as in Windows, with an
  arm64 Python. An x86-64 Python under Rosetta has no build, and there the
  extra installs nothing. On an Intel Mac the extra installs nothing too, and
  `hearth --doctor` says voice is unavailable. On Apple silicon with macOS 13
  or older, `uv sync --extra voice` and `--extra all` fail: use
  `uv sync --extra documents --extra mcp` for the other extras.
- **Linux on x86-64 or 64-bit ARM (aarch64):** PortAudio, such as
  `sudo apt install libportaudio2` on Debian and Ubuntu, and glibc 2.28 or
  later. With an older glibc, with musl as in Alpine, or with a 32-bit Python
  on a 64-bit kernel, there is no build, and `uv sync --extra voice` and
  `--extra all` fail: use `uv sync --extra documents --extra mcp` for the
  other extras. On other processors, such as 32-bit ARM, the extra installs
  nothing.
- **An x86-64 processor:** ptts's builds for Windows and Linux, which run
  Phonon, need AVX2, FMA and F16C, as ptts's own notes say. Some Pentium,
  Celeron and Atom chips lack them: there, voice says so and stays off.
- **WSL2:** the microphone and speakers come through WSLg, Windows' own
  sound, which PortAudio reaches through ALSA's PulseAudio plugin:

  ```bash
  sudo apt install pulseaudio-utils libportaudio2 libasound2-plugins
  ```

  `pactl info` should then name `RDPSource` as the default source. If Hearth
  still finds no microphone, run `wsl --shutdown` in PowerShell and open WSL
  again. WSLg's sound has open problems of its own, such as streams that time
  out and crackling playback, so if it keeps failing, run Hearth in Windows.
- **Python 3.15:** not yet. onnxruntime, which the model that listens runs
  on, has no build for it. Hearth's own `.python-version` is 3.13.

`hearth --doctor` says whether the extra is installed, which microphone and
speakers voice would use, and whether the models are downloaded. Where voice
has no build, on Python 3.15, or on a processor that lacks what ptts needs,
it says `voice unavailable` and why. Where the extra could not install, as
with musl, it says `voice not installed`. Without PortAudio it says
`voice installed`, and then what to install.

## The models

The first time voice starts, Hearth asks to download two models from Hugging
Face, about 711 MB, into `~/.hearth/voice` (`HEARTH_HOME`'s `voice` folder):

| To | Model | Download | Licence |
|---|---|---|---|
| listen | [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), English only, int8 | 646 MB | CC BY 4.0 |
| speak | [Phonon 31m](https://huggingface.co/gradium/phonon-31m-en), q8_0, with the voice Juniper | 65 MB | Apache-2.0 |

- **Pinned:** both repositories change often, so Hearth downloads the commits
  it was tried with, and the extra pins `ptts` and `onnx-asr`, which run them.
  A newer commit goes in a folder of its own.
- **Offline after that:** voice loads the models from that folder and never
  goes to the network again. Removing the folder downloads them again.
- **What the download sends:** no Hugging Face token, even if one is saved,
  and with Hugging Face's telemetry off. onnxruntime's usage data, which its
  Linux build sends by default, is turned off too.
- **In memory:** the two models take about 1 GB once loaded.
- **Phonon:** its makers don't say what it was trained on.

Speech recognition uses Parakeet TDT 0.6B v2 by NVIDIA
(https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/), as converted to ONNX and
quantized to int8 by Ilya Stupakov
(https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx).

## Talking to Hearth

- **Turning it on:** `hearth --voice` starts a chat with voice on, and `/voice`
  turns it on or off in a chat.
- **Talking:** press Enter on an empty line. "Listening" shows once the
  microphone gives sound, which takes about half a second in Windows: start
  talking then, or your first word may be lost. Press Enter when you are done,
  or Ctrl-C to throw the recording away. Hearth keeps the first 60 seconds.
- **Before it is sent:** Hearth shows `Heard: ...` and asks `Send it?`. Enter
  sends it. `n` doesn't, and Up at the prompt then brings the words back, to
  put right and send. In Windows, Hearth shows them once more as it hands them
  to the console, which keeps the lines it reads for Up. It doesn't when you
  have already typed more after `n`, which the console would read first.
  Spoken file names can come out as words or with a stray space, such as
  `notes. txt`.
- **The reply:** read aloud without its Markdown, and without code blocks,
  tables or Hearth's own notes, the ones in parentheses that say what Hearth
  did, such as stopping at its step limit. "The rest is on the screen." says
  when something was left out, and "The reply is on the screen." when nothing
  was left to read. Code within a line is read, such as a file name, and a
  web address is read as its site's name.
- **Stopping it:** Ctrl-C at the prompt stops the reply being read. Enter on an
  empty line stops it too, and starts recording at once, so that you can
  answer without waiting for its end: Ctrl-C then throws the recording away.
  You can type while it reads, and sending what you typed stops it as well.
- **Questions:** a tool's question, such as `Allow bash?`, is still typed.
- **Typed messages:** with voice on, the reply to a typed message is read
  aloud too.

With voice on, the model is told that replies are read aloud, and asked for
short ones without Markdown, lists, tables, code or links. That goes at the
end of its instructions, so turning voice on or off changes nothing before it.

Voice is for the chat in a terminal: `--voice` is refused with `-p`, and when
the input is not a terminal. VS Code's chat (`hearth serve`) has no voice.

## How long it takes

The aim was about 10 s from the end of "Turn off the kitchen lights." to the
first sound of the reply (#168). The time you take to check the words heard is
not counted. Each part was timed on its own, and the parts are added up.

| Part | Desktop, Ollama on an RTX 4080 SUPER | Laptop, Lemonade on the Ryzen AI NPU |
|---|---|---|
| Recording stops | not timed | 0.05 s |
| Hearing it (Parakeet, on the CPU) | 0.07 s | 0.15 s |
| The model's turn, tool call included | 1.5 s (`bonsai-2:27b`) | 30.3 s (`Qwen3.5-4B-NPU`) |
| First sound (Phonon, on the CPU) | 0.04 s | 0.05 s |
| **Sum** | **1.6 s** | **about 30.5 s** |

- **The desktop** (Ryzen 7 9800X3D, in WSL2) was timed on 2026-12-23, in a
  trial of the two models before this code was written (#168). The model's
  turn is the median of 5 runs of the benchmark's `home-lights-off`.
- **The laptop** (Ryzen AI 9 365, in Windows) ran Hearth's own code on
  2026-12-23. Hearing is the median of 10, with the laptop charging. The
  first sound, from `Speaker.say` to sound reaching a stand-in for the
  speakers that asks for 2.7 ms at a time, is the median of 10 on 2026-12-24,
  on battery at 8%: ptts gave its first piece of speech after 0.046 s. The
  model's turn is the median of 5 runs of `home-lights-off` in voice mode, on
  battery; all 5 passed, in 2 steps. "Recording stops" comes from the sketch
  this code grew from.
- **The NPU misses the aim threefold.** Each of the turn's two steps reads the
  prompt again, about 3,500 tokens, in 7.7 s, and the model writes about 10
  tokens a second: 107 tokens for the tool call, then 31 for the answer.
- **Voice mode's part of the prompt** adds 78 tokens, about 0.2 s a turn. With
  it and without it, `home-lights-off` passed 5 of 5. Five other tasks of the
  house, the calendar, email and reminders passed 7 of 10 both ways, in 2
  runs each.
- **Not counted:** opening the speakers for each reply, 0.16 s on the laptop
  (the median of 10, with MME and the laptop's own speakers, on battery), and
  the speakers' own delay, which was not measured. Opening the microphone
  took about 0.14 s.
- **Loading:** both models took 2.75 s to load on the laptop, once, when voice
  starts.

## When it doesn't work

- **"The microphone gave only silence."** It is probably muted, or the system
  keeps programs from it. In Windows: Settings > Privacy & security >
  Microphone, and let desktop apps use it. On the laptop, the keyboard's
  microphone key turned on Windows' own mute, and Hearth then got silence
  and said so. Whether the privacy switch gives silence too was not checked.
- **Hearth hears you though the microphone is muted:** Win+Alt+K mutes only
  apps that support Windows' call mute, and Hearth doesn't. Use the keyboard's
  microphone key, which turns on Windows' own mute, as it did on the laptop.
- **"Voice has no build for this system"** or **"Voice's speech needs a
  processor with AVX2"**: see [Installing](#installing).
- **"Can't open the microphone"** or **"no microphone found"** in
  `hearth --doctor`: in WSL, see [Installing](#installing). A microphone or
  headset plugged in after Hearth started is found only once Hearth starts
  again.
- **"Couldn't download the voice models"**: Hugging Face could not be reached.
  `/voice` tries again. It keeps the files already downloaded, and starts the
  one that was cut off again from its beginning.
- **"Couldn't load the voice models"**: remove `~/.hearth/voice`, and `/voice`
  downloads them again.

## Not checked

- More than one person, a noisy room, and microphones other than the
  laptop's own: the trial through Hearth had one person, in Windows (#168).
- Up after `n` in Windows outside Windows Terminal, such as in VS Code's
  terminal, and Ctrl-C in the moment Hearth hands the words to the console.
  In Windows Terminal, Up brought them back.
- macOS, Linux outside WSL, and Windows on Arm.
- A processor without AVX2, or one numpy can't run on: the check that turns
  voice off there was tried only with numpy's answer replaced.
- A 32-bit Python: the check for it was tried only with Python's answer
  replaced. On 32-bit Windows, uv's dry run installs the other extras. That
  the extra fails for a 32-bit Python on a 64-bit system follows from the
  markers and onnxruntime's builds, but was not tried.
- The delay of the speakers themselves.
