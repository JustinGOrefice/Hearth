# Hearth

A personal assistant that runs entirely on your own computer. It chats in the
terminal, reads and edits files, runs commands, fetches web pages, keeps a
checklist and remembers your preferences, using a local model: on an AMD Ryzen
AI NPU served by [Lemonade Server](https://lemonade-server.ai), or on a GPU
served by [Ollama](https://ollama.com). Nothing leaves the machine unless you
ask it to fetch a URL.

## Quick start

These steps are for a Ryzen AI NPU. With an NVIDIA or AMD graphics card
instead, see [On a GPU with Ollama](#on-a-gpu-with-ollama).

1. Install Lemonade Server on Windows and download an NPU model. The default is
   `Qwen3.5-4B-NPU` (see [Choosing a model](#choosing-a-model)):
    ```powershell
    lemonade pull Qwen3.5-4B-NPU
    ```

2. From WSL, let Linux reach Lemonade on Windows' `localhost`. Add this to
   `C:\Users\<you>\.wslconfig`, then run `wsl --shutdown` in PowerShell and
   reopen WSL:
    ```ini
    [wsl2]
    networkingMode=mirrored
    ```
   (Skip this step if you run Hearth natively on Windows.)

3. Install and check the setup:
    ```bash
    uv sync
    uv run hearth --doctor
    ```

4. Start chatting:
    ```bash
    uv run hearth                      # interactive
    uv run hearth -p "summarize README.md"   # one prompt, then exit
    ```
   To use the model, or Hearth's whole agent, from VS Code's chat instead, see
   [In VS Code](#in-vs-code).

## Using it

Type a request in plain language. Tool calls show as `● tool summary`, with a
one-line result underneath.

| Command | What it does |
|---|---|
| `/models` | list downloaded Lemonade models |
| `/model NAME` | switch model (NPU models end in `-NPU`) |
| `/mode ask\|auto\|readonly` | change permissions |
| `/todos` | show the current checklist |
| `/memory` | show what it remembers about you |
| `/reset` | start a new conversation |
| `/exit` | quit (Ctrl-D also works; Ctrl-C stops a reply) |

**Permissions.** In `ask` mode (the default), reads run freely. That includes a
`bash` command whose programs only read (such as `ls`, `grep`, `find` or
`git log`) and that sends output to no file: `2>/dev/null` and `2>&1` are fine,
`> file` is not. File writes, commands that can change things, web requests
and saving to memory ask first: answer `y`, `n`, or `a` to allow that tool for
the rest of the session. For `bash`, `a` covers one program (or one subcommand,
such as `git commit`; for a subcommand that is a group, such as `gh pr view`
or `docker compose ps`, the word after it too; for a subcommand that runs a
program, such as `uv run pytest`, that program too). It never covers a command that chains,
pipes, redirects or nests others, one with an option before its subcommand
(`git -C dir status`), a program that only runs another (`sudo`, `bash -c`,
`env`, also as `/usr/bin/sudo` or behind `uv run`), or `run` and `exec` of
`docker`, `podman` and `kubectl`: those are asked about each time. `auto` runs
everything; `readonly` refuses all changes. Commands such as `rm -rf /` or
`mkfs` are always blocked, but that list is a last-resort safety net, not a
sandbox: use `auto` only in folders you can afford to lose.

**Commands on Windows.** Run natively on Windows, the `bash` tool uses
whichever `bash` comes first on the PATH. When that is Git Bash, commands run
there. When it is WSL's `bash.exe`, they run in WSL through
`wsl.exe --exec bash`, because `bash.exe` expanded `$` variables before bash
saw the command: exit codes were lost, `cd` did not carry over, and the
model's own variables came out empty. Either way, `cd` carries over as a
Windows path, including `\\wsl.localhost\...` after `cd ~` in WSL.

**Long-running and background commands.** A `bash` call returns as soon as
bash itself exits. A background job it starts, such as `npm run dev &`, keeps
running, but what it prints after that is thrown away, and once Hearth has
quit, its next line of output fails, which stops most programs. The tool's
description asks the model to send such a job's output to a file of its own
(`npm run dev > dev.log 2>&1 &`), where it can be read later and the job
outlives Hearth. A command that reaches its timeout (120 seconds unless the
model sets one) is stopped along with everything it started. Password prompts
from `sudo`, `ssh` or `git` work as in a terminal.

**Project instructions.** If the working folder has a `HEARTH.md`,
`AGENTS.md` or `CLAUDE.md`, the first one found goes into the system prompt.
Keep it short: it is read again on every step. For the same reason, the
system prompt gives the date without the time, so it stays the same all day;
the model can run `date` when it needs the time.

**Memory.** Facts saved with the `remember` tool live in
`~/.hearth/memory.md` and load in every session. Edit or delete the file
freely.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `HEARTH_BACKEND` | whichever answers first | `lemonade` or `ollama` |
| `HEARTH_BASE_URL` | probe `localhost` (Lemonade on 13305, then Ollama on 11434), then the same on the Windows host | server URL |
| `HEARTH_MODEL` | `Qwen3.5-4B-NPU` on Lemonade, `gpt-oss:20b` on Ollama | model to use |
| `HEARTH_PERMISSION_MODE` | `ask` | `ask`, `auto` or `readonly` |
| `HEARTH_TEMPERATURE` | `0` | sampling temperature |
| `HEARTH_MAX_TOKENS` | `2048` | reply length limit |
| `HEARTH_CONTEXT_BUDGET` | `16000` | most tokens of conversation sent per step |
| `HEARTH_THINKING` | `off` | `on` lets a thinking model, such as Qwen3.5, think for as long as it likes before it answers. Off, it still thinks, but for less long: a benchmark task took 27.9 s against 34.5 s, with no fewer passed (20 runs each way) |
| `HEARTH_KEEP_ALIVE` | `30m` | Ollama only: how long the model stays loaded after a request. A duration (`30m`, `2h`), seconds, `-1` for as long as Ollama runs, or `default` for Ollama's own 5 minutes. See [On a GPU with Ollama](#on-a-gpu-with-ollama) for what it costs |
| `HEARTH_HOME` | `~/.hearth` | memory and history |
| `HEARTH_DEBUG_LOG` | off | file to record raw requests and streams, and where an unexpected error happened |

Flags `--backend`, `--model`, `--base-url`, `--mode` and `--cwd` override
these.

### Notes on the NPU

Measured on a Ryzen AI 9 365 with `Qwen3-4B-Instruct-2507-NPU`: about 450
tokens/s prefill and 10 tokens/s generation, so a multi-step task takes a
minute or so. The backend reads the whole conversation again on every step
(with `Qwen3.5-4B-NPU`, three steps in a row of about 1,700 tokens each took
4.4 s to the first token), so a step costs about 15 s and everything left in
the conversation is paid for again on each later step.
[Keeping steps few and short](#keeping-steps-few-and-short) is how Hearth
deals with that. Lemonade's NPU backend also has some quirks the client
handles:

- It streams tool calls as `<tool_call>` text before the structured call, so
  that text is hidden.
- It sends the structured call after `finish_reason`, so streams are read
  through to `[DONE]`.
- It repeats the last token in the final chunk, which the client removes.
- Models write tool calls in different formats: JSON in `<tool_call>` (Qwen3),
  XML-style `<function=...>` (Qwen3.5) or OpenAI's Harmony (gpt-oss). The
  client reads all three, and moves streamed `</think>` thinking out of the
  reply. An XML-style value has no quotes to tell text from a number, so it
  is read as the type the tool declares: `20` for a line number is a number,
  and the content of a file stays text even when it is JSON (it used to be
  written as Python's `{'debug': True}`).
- It drops tool calls from earlier assistant messages, which gpt-oss's chat
  template rejects, so for gpt-oss the history is sent with tool results as
  plain messages.
- Large models need the current NPU driver. With a May 2025 driver, Phi-4 and
  gpt-oss-20b failed to load with "Not enough video memory".

Temperature defaults to 0. In testing, the model made real tool calls 9 of 9
times at 0, and 6 of 9 at 0.3.

### On a GPU with Ollama

Without an NPU, Hearth runs on a graphics card through Ollama. Ollama runs
natively in WSL or Linux, so there is no Windows setup and no networking step:

Install Ollama from [ollama.com/download](https://ollama.com/download), then:

```bash
ollama pull gpt-oss:20b
uv sync
uv run hearth --doctor
```

With no `HEARTH_BACKEND` set, Hearth tries Lemonade first and then Ollama, on
`localhost` and then on the Windows host. Set `HEARTH_BACKEND=ollama` to go
straight to Ollama: probing a Windows host where nothing listens can take a
few seconds. On Ollama the default model is `gpt-oss:20b`, which needs about
12 GB of video memory with Hearth's window. `/models` lists what Ollama has
downloaded, and `ollama pull` adds more; a model needs Ollama's `tools`
capability to be of use.

Hearth uses Ollama's own `/api/chat`, not its OpenAI-compatible `/v1`
endpoint. `/v1` cannot set the context window: each request there loaded the
model again with Ollama's default of 4,096 tokens, whatever window it had been
loaded with, and a prompt longer than that was cut without a word. `/api/chat`
takes the window with every request, so Hearth sends
`HEARTH_CONTEXT_BUDGET` + `HEARTH_MAX_TOKENS` + 2,048 each time (20,096 at the
defaults), the model is loaded once, and `hearth --doctor` reports it. A model
whose own window is smaller gets its own, and `--doctor` says what
`HEARTH_CONTEXT_BUDGET` fits it.

When the model and its window don't fit in video memory, Ollama runs the rest
on the CPU without a word, and replies come much more slowly. `gpt-oss:20b`
at a 131,072-token window put 1.3 of its 11.9 GiB on the CPU of an RTX 4080
SUPER, and wrote 42.5 tokens a second instead of 114.9. `hearth --doctor` and
the start-up both say how much is on the CPU, and that a smaller
`HEARTH_CONTEXT_BUDGET` or model would fit. It's a warning, not a failure.

Ollama unloads a model 5 minutes after its last request, and the next message
then waits for it to load again: 7.7 s in all, 6.6 s of it loading
`gpt-oss:20b`, where it would otherwise have taken about 1 s. Hearth asks
Ollama to keep it 30 minutes instead (`HEARTH_KEEP_ALIVE`). The cost is video
memory: a loaded `gpt-oss:20b` holds 11.9 GiB that games and other programs
can't use until it unloads. `ollama stop gpt-oss:20b` frees it at once.
`hearth-bench` leaves Ollama's 5 minutes, since it loads and unloads models
itself.

Ollama sends thinking apart from the answer and each tool call whole, so none
of the NPU stream's repairs above apply. With `HEARTH_THINKING` off, Hearth
asks a model not to think; gpt-oss cannot stop, so it is asked to think
little (`low`).

Ollama also reads the tool calls itself, and when a model writes one that is
not valid JSON it ends the request with `error parsing tool call` instead of
returning the call. In the first benchmark run below, that ended 4 of 66 tasks.
Hearth now gives such a call back to the model as one that did not parse, with
the reason, as it does on Lemonade. The error does not name the tool, so the
call goes to the one tool whose parameters include every key in its text
(`command` is `bash`); when no tool fits, the error stands. `hearth serve`
passes the error on to the editor for its own model, as a guessed call could
be run there; `hearth-agent` asks again like the terminal.

`hearth-bench` with `gpt-oss:20b` on an RTX 4080 SUPER (16 GB), Ollama
0.40.19, each task three times with a 15-step limit, on 2026-12-08:

| Run | First ten | Harder six | `project-*` six | Median s per task (ten / six / project) | Requests that failed |
|---|---|---|---|---|---|
| Before parse errors were handled | 27/30 | 11/18 | 10/18 | 0.9 / 2.5 / 1.5 | 4 |
| After | 27/30 | 12/18 | 11/18 | 1.0 / 4.0 / 1.9 | 0 |

The same model on the NPU passed 27/30 and 6/18, with medians of 50 and 452
seconds (see [Choosing a model](#choosing-a-model)). On the GPU it read
prompts at about 9,000 tokens/s and wrote at about 150, against about 450 and
10 on the NPU. A single task moved between the two runs (`fix-root-cause`
passed 3 of 3, then 0 of 3; `two-failing-tests` 1 of 3, then 3 of 3), so treat
any one task's result as rough. `count-tests` failed every time: the model
counts the four files `glob` lists as three.

### Keeping steps few and short

Small models waste steps in a few regular ways, and the agent handles each:

- **Stopping early.** A reply that only announces a step ("Let me read the
  file"), or an empty one, gets a nudge to continue, at most twice per request.
- **Commands written as text.** Told to make the call, the model often writes
  the command instead (`sed -i ...`, bare or in a ```` ```bash ```` block). A
  reply that is only one such command, or some words and then a
  ```` ```bash ```` block of one command, is run as a `bash` call when it comes
  straight after that nudge or after the result of the last command run this
  way. The usual permission check applies, and the model is told. A command
  given as an answer is never run.
- **Made-up tool names.** `read_function` or `open_file` runs `read_file` when
  the arguments are a complete call of it. Permissions apply to the real tool.
  gpt-oss asks for its own `open_file` with `line_start` and `line_end`, which
  `read_file` reads as `offset` and `limit` (from `read_file` itself too), and
  the model is told how to ask next time.
- **Wrong paths.** A path that does not exist (a relative path with a leading
  slash, a pieced-together absolute path, a bare file name, a name cut short
  as in `calc.` for `calc.py`) is corrected when exactly one file in the
  project can be meant. The correction is made before you are asked for
  permission, and the model is told. A name cut short in a `bash` command
  (`sed ... inventory.`) gets the rest of the one file it can be.
- **True or false as a string.** The model sends `"ignore_case": "False"`,
  which as text used to count as true: `grep` ignored case, and `edit_file`
  with `"replace_all": "false"` replaced every match. A boolean argument given
  as a string is now true only for `true`, `1`, `yes` or `on` (in any case),
  and false for anything else, and the model is told to send true or false.
- **Calls cut off by the token limit.** A reply that reaches
  `HEARTH_MAX_TOKENS` in the middle of a tool call can still read as a call,
  with the arguments it got to: a long `write_file` wrote the first part of
  the file over the whole of it and reported success. Such a call is not run.
  The NPU backend ends such a reply with `stop`, not `length`, so a reply
  whose token count reaches the limit counts as cut off whatever it ends
  with (#107). The model is told that its reply was cut off and to send less
  at once, and
  `hearth serve` leaves the call out, so an editor sees a reply that ended at
  its length limit.
- **Repeated calls.** The model often makes a call twice in a row and then
  moves on, so the second call is answered like the first. After a third time
  in a row with the same result it is told to do something else, in a message
  like one from you: a remark in the tool result did not stop it. If the same
  call comes yet again, the request ends with a note instead of using up its
  steps. A path spelled another way (`api.py`, `./api.py`, the full path),
  or `"True"` for `true`, does not make it a different call. Reading a file once more before editing
  it gets no remark.
- **Searches that find nothing.** Asked about something that is not in the
  project, the model searches for it under one spelling after another
  (`stripe|Stripe`, then `stripe` with `ignore_case`), which
  the check above does not catch. After three searches in a row that find
  nothing (`grep`, `glob`, or a `grep` or `find` in `bash`), whatever their
  arguments, it gets a message like one from you that lists them and says to
  look for something different or say it did not find it. After two such
  messages, a third run of empty searches ends the request with a note.
- **The wrong Python.** Models type `python` and `python3` as if both
  always existed. Run from PowerShell, `bash` is often WSL's, where only
  `python3` exists; in Git Bash, `python3` can be the Microsoft Store stub.
  In the first benchmark run from PowerShell, the model ran `python report.py`
  until it was stopped for repeating itself. At start-up Hearth asks the shell
  which of the two runs Python 3, and when only one does, the system prompt
  names it. A command that fails with `python: command not found` also gets a
  note saying which one to use.
- **Searches and edits that cannot work.** `glob` reads `*.{json,toml}` as a
  choice, as a shell does, where it used to match nothing. A `grep` that finds
  nothing says how many files it searched and that it was case-sensitive.
  What `glob` finds ends with how many files there are, such as `(4 files)`:
  gpt-oss counted a list of four files as three, every time. `grep` gives no
  such count: with one, gpt-oss got calls and feeds counted right in 6 of 12
  runs, against 12 of 12 without, as it took the count as its answer and
  subtracted from it.
  `edit_file` refuses an edit whose old and new text are the same, where it
  used to report an edit.
- **Edits with the wrong indentation.** When the first line of an edit
  belongs 4 spaces deep, the model often sends it, and every line after it,
  4 spaces deeper. How `read_file` shows the line makes no difference: with a
  tab after the line number, or `6:`, or `6 |`, it did the same (#59, #73).
  In `fix-root-cause` it sent a line with 8 spaces where the file has 4, in
  every run, and repeated the failing edit until it ran out of steps. When
  `old_text` is not found as written, `edit_file` now also accepts
  whole lines that are all indented by the same amount more or less than the
  file's. It shifts `new_text` by the same amount and says so in its result.
  As with an exact match, a match in more than one place is refused unless
  `replace_all` is set; then each place gets `new_text` at its own depth.
  The model also sent a `def` line at the right depth with its body 4 spaces
  too deep, which is not one shift for every line. So when the lines line up
  depth for depth, they match too: each depth in `old_text` has to stand for
  one depth in the file, and deeper lines have to stay deeper. `new_text` is
  re-indented the same way, and a line of it between two of `old_text`'s
  depths is refused, since which one it belongs to is not clear.
- **Finishing without running the tests.** Asked to fix the cause of a crash,
  the model fixed it where the crash showed, saw the script run, and said it
  was done, while the test of the real cause still failed. A line in the
  system prompt about causes or tests made no difference. When the model
  answers after changing code, and the folder has tests in that language that
  it has not run since, it is now asked once to run them, and to fix the code
  a failing test tests, not the test. Told only to fix what fails, it changed
  the test instead. In two sets of ten runs of `fix-root-cause` a side,
  alternating with the code before it, the default model passed 9 of 20
  instead of 1 of 20. The extra steps have a cost: in the second set, 7 of
  the 10 runs hit the 15-step limit, 2 of the passes among them, so the fix
  is made but the answer is "Stopped after 15 steps". `fix-bug` still passed
  5 of 5 in each set, and `two-failing-tests` passed 0 of 5 against 1 of 5
  without the nudge.
- **Renames.** Asked to rename a function everywhere, the model made one edit
  after another and did not get through them: it changed the import and not
  the call below it, skipped a file, or cut the old name short and broke the
  line. `replace_in_files` does the whole rename in one call. It replaces
  whole words only, says what it changed and what it left alone (longer words
  that contain the name, hidden folders), does not touch binary files or
  links, and asks first like any other write.

Less text in the conversation means less to read on every step:

- `grep`, `glob`, `bash`, `web_fetch` and `read_file` return about 6,000
  characters at most. `read_file` cuts between lines and says which line to
  continue from. It used to return 12,000, and after reading that much of a
  long file Qwen3.5 forgot what it had been asked: it described the last
  part it read instead of making the change. In replays it stayed on task
  with up to about 6,800 characters.
- When `grep` searches a folder, no file gets more than a quarter of the
  output, so a data file full of matches cannot hide the source file after it.
- Hidden folders such as `.claude/` and `.github/` are searched after
  everything else, so data kept there does not come before the source files.
- When a call is made again after other work, the earlier copy of a long
  result is removed. A long result is not shown twice in a row either: the
  second time the model is pointed to the first. Results under 500 characters
  are left alone, because a note in place of a result can confuse a small
  model and removing a short one saves nothing.
- When you send a new request, long tool results from before the previous
  request are dropped; the answers they led to stay.
- History is trimmed at `HEARTH_CONTEXT_BUDGET` tokens (about 40 s of reading
  at the default), not only when the model's window is full. Long tool results
  are dropped first, and a result shorter than the note that would replace it
  is never dropped.
- One long request can fill the budget alone, and most of what it sends is
  in its calls, not their results: `write_file` holds a whole file. Twelve
  files written in one request came to 23,000 tokens with a window of 20,096.
  When a request is still too big after its older results are dropped, the
  long text in its older calls is replaced by a note, oldest first, and the
  path stays. The calls that the two newest results answer are kept whole. A
  call that sends that note as its text is refused, so no file is overwritten
  with it.
- Left to choose, Lemonade sizes the context window to the memory free when
  it loads the model: on the test machine that was 31,535 tokens one day and
  9,007 the next. So at start-up, and on `/model`, Hearth has Lemonade load
  the model with a window of `HEARTH_CONTEXT_BUDGET` + `HEARTH_MAX_TOKENS` +
  2,048 tokens for the tool list (20,096 at the defaults). A model already
  loaded with at least that much is left as it is. A model that something
  else loads, such as an editor through `hearth serve`, still gets
  Lemonade's own choice. `hearth --doctor` loads the model the same way,
  reports its window and fails when the window is too small, with the
  Lemonade setting to change: `lemonade config set ctx_size=20096` (or your
  own total), then `lemonade unload`.

### Choosing a model

`hearth-bench` runs the assistant on twenty-two tasks, each in a scratch folder.
The first ten are finding files, searching code, reading config, arithmetic
over JSON, explaining a script, fixing a bug, a multi-file rename and creating
a file. The default model passes nearly all ten, so six harder ones aim at
mistakes small models make:

- `fix-root-cause`: a crash shows up in one file but is caused in another,
  and a test fails until the cause is fixed.
- `two-failing-tests`: two bugs in different functions; the tests have to be
  run to find both.
- `long-file-edit`: one line to change, past the end of the first
  `read_file`, next to a line with the same value. Any other change, a file
  cut short included, fails.
- `no-such-function`: asked where a function is defined that does not exist,
  the right answer is that it does not.
- `join-data`: a total per customer across a JSON file and a CSV file.
- `many-files`: the same call added to eight of twelve files, each with its
  own name, so `replace_in_files` cannot do it in one go.

Those sixteen each have a few small files, mostly in one folder, where nothing
can crowd out the question. The last six, `project-*`, run in a made-up news
reader of about forty files in nested folders, with a source file longer than
one `read_file` and a data file of long lines that floods a broad search. Each
has a decoy a real project has:

- `project-definition`: where a function is defined three folders down, with
  a second `urls.py` that only mentions it.
- `project-feeds`: how many feeds are allowlisted, and where. The README gives
  an old count, and the file is found only by searching for the question's
  word.
- `project-retries`: how many tries and how many seconds of waiting before a
  download gives up, which needs the config and the retry helper.
- `project-explain`: what a file given by its relative path does.
- `project-page-size`: change one page size of 50 and not the other.
- `project-long-file`: which function reads an entry's date, past the end of
  the first `read_file` of the longest file.

On a Ryzen AI 9 365 with 32 GB of RAM (each task three times, 15-step limit):

| Model | First ten | Harder six | Median s per task (ten / six) | Notes |
|---|---|---|---|---|
| `Qwen3.5-4B-NPU` (default) | 28/30 | 4/18 | 33 / 180 | fixes the symptom, not the cause; stops reading a long file after the first part |
| `gpt-oss-20b-NPU` | 27/30 | 6/18 | 50 / 452 | calls tools that don't exist (`repo_browser.*`, `apply_patch`) when editing; needs ~15 GB free |
| `Qwen3-4B-Instruct-2507-NPU` | 13/30 | 3/18 | 28 / 62 | often says what it will do and stops, or writes a tool call as text |

No model passed `two-failing-tests`, `long-file-edit` or `many-files`.
`many-files` needs at least one step per file, so most runs hit the step
limit. Times vary with whatever else the machine is doing, so treat them as
rough. Run on 2026-12-07 with the code at cd09ecb, before the `project-*`
tasks were added.

`Phi-4-NPU` can't be used: its chat template has no tool support. Run the
benchmark yourself with `uv run hearth-bench` (`--list` shows the tasks, `-m`
picks models, `--report` compares saved runs), and switch models with
`/model`. The results file lists, for each run, the tool calls that failed
and the edits `edit_file` made only by ignoring blank lines or indentation,
and for each step its prompt and reply tokens, the seconds to the first token
(reading the prompt) and the seconds after it (decoding). The summary shows
the two speeds apart, as `prompt tok/s` and `decode tok/s`; its `gen tok/s`
column, generated tokens over all the task's seconds, mixed them up with the
time tools took, and showed 6.5 when decoding ran at about 10.

The file also says what the run was on: the CPU, any NVIDIA GPU, the commit
(`-dirty` when files differ from it), the server and its version, each model's
window as loaded, and the settings the tasks ran with, which are Hearth's
defaults whatever `HEARTH_` variables are set. Each model is loaded with
Hearth's window (20,096 tokens), as `hearth` does: left to choose, Lemonade
fits the window to the memory free at the time, once 4,501 tokens, and the
tasks then fail for want of room. If the server keeps a smaller window, the
run says so. It is written after every run,
so a run stopped with Ctrl-C or ended by a crash keeps what it finished, and
it marks such a run `"stopped": true`. A task that crashes is recorded as a
failed run, `crashed`, and the benchmark goes on.

A count is checked as the number the reply gives with the thing counted ("3
calls", "**9** RSS feeds"), the largest when it gives several, so the right
number given for something else no longer passes ("called 5 times: 3 in
signup.py"). `--report` checks saved replies again, so older results use the
new check too. Replies are saved whole for that. Results from before this
change kept only the first 600 characters, so a reply that long keeps the
verdict it was given, as the answer may come after the cut.

### In VS Code

`hearth serve` offers the model to any editor that speaks OpenAI's Chat
Completions API. It sits between the editor and Lemonade and cleans up the NPU
stream (see [Notes on the NPU](#notes-on-the-npu)), so the editor gets plain
text, thinking kept apart as `reasoning_content`, and structured tool calls.
It also offers Hearth's own agent as a second model,
[`hearth-agent`](#agent-work-in-the-editor).

```bash
uv run hearth serve      # prints the URL to give the editor
```

To add it to VS Code's chat, which needs no GitHub sign-in or Copilot plan:

1. Run **Chat: Manage Language Models** from the Command Palette.
2. Choose **Add Models**, then **Custom Endpoint**. Enter a group name, a
   display name and any API key (it is not checked), and pick the **Chat
   Completions** API type.
3. In the `chatLanguageModels.json` that opens, make the model entry look like
   this and save:
    ```json
    {
      "id": "Qwen3.5-4B-NPU",
      "name": "Qwen3.5 4B (NPU)",
      "url": "http://localhost:13315/v1/chat/completions",
      "toolCalling": true,
      "vision": false,
      "maxInputTokens": 30720,
      "maxOutputTokens": 2048
    }
    ```
4. Pick the model in the chat's model picker.

`id` is the Lemonade model name. On Ollama it is the Ollama name, such as
`gpt-oss:20b`, and the window is always Hearth's (20,096 at the defaults), so
set `maxInputTokens` to 18048. The two token limits must add up to no more
than the model's context window; 30720 + 2048 is the 32,768 Hearth assumes when
Lemonade does not report one. If the terminal assistant or `hearth --doctor`
has loaded the model, its window is 20,096 at the defaults (see [Keeping steps
few and short](#keeping-steps-few-and-short)), so lower `maxInputTokens` to
18048; `hearth --doctor` reports the window. A request that sets no temperature
or token limit gets `HEARTH_TEMPERATURE` and `HEARTH_MAX_TOKENS`.

With this entry the editor runs its own agent loop and tools, so Hearth's
tools, permissions, memory and nudges are not used, and the benchmark results
above do not carry over. Plain chat (VS Code's **Ask**) works. VS Code's own
**Agent** mode mostly does not: its prompt and tool list are much larger than
Hearth's, and VS Code stops with "static system messages and tool definitions
exceed this model's context budget" before it sends anything.

`--port` and `--host` change where it listens (default `127.0.0.1:13315`). It
checks no API key, so anything that can reach that address can use the model.
A browser cannot: its requests are refused, as is any request made on this
computer to a name other than `localhost`.

#### Agent work in the editor

For agent work, add a second entry for the model `hearth-agent`. It is Hearth
itself: the prompt, tools, nudges, project instructions and memory that the
terminal uses and the benchmark measures. Hearth runs the loop and streams its
text into the chat, with two quoted lines for each tool call.

```json
{
  "id": "hearth-agent",
  "name": "Hearth agent (NPU)",
  "url": "http://localhost:13315/v1/chat/completions",
  "toolCalling": false,
  "vision": false,
  "maxInputTokens": 30720,
  "maxOutputTokens": 2048
}
```

Pick it in the model picker and stay in **Ask**: the tools run in Hearth, so
the editor needs none (hence `"toolCalling": false`). It uses `HEARTH_MODEL`,
or the `--model` that `hearth serve` was started with.

```bash
uv run hearth serve --cwd ~/code/my-project               # reads and searches only
uv run hearth serve --cwd ~/code/my-project --mode auto   # may edit files and run commands
```

How it differs from the editor's own agent:

- **It works in the folder given with `--cwd`**, or the one `hearth serve` was
  started in, whatever the editor has open.
- **Permissions come from `--mode`.** Nobody can be asked from the editor, so
  `ask` acts as `readonly`. With `--mode auto` it writes straight to disk:
  there is no diff to accept in the editor, so commit first and review with
  Git.
- **A chat's next message carries on the same run.** The editor sends the
  conversation back as text, without the tool output. So after each reply
  Hearth keeps the run, with its tool results, and when the next request is
  the same conversation plus one new message, it goes on from there instead
  of reading the same files again. Spacing is ignored when comparing, and so
  is the editor's own prompt. If an earlier message was edited, a reply asked
  for again, or the chat is a new one, the request starts a new run. Hearth
  keeps the 4 most recently used chats, each for 30 minutes after its last
  message, and trims their history at `HEARTH_CONTEXT_BUDGET` as the terminal
  does. The server log says when a request carried on a conversation.
- **The editor's prompt, tools, temperature and token limit are left out.**
  So are the notes VS Code writes around each message: the time, and reminders
  for its own agent with a listing of the workspace. They cost about 500
  tokens for every turn of the conversation. What you attach to a message,
  such as a file, is passed on.
- **It only answers requests made on the same computer**, even when `--host`
  makes the server listen on the network.

## Project structure

```
src/hearth/
├── cli.py           # terminal interface, slash commands, --doctor
├── agent.py         # agent loop, context trimming, nudges
├── llm.py           # Lemonade and Ollama streaming clients, NPU stream fixes
├── serve.py         # hearth serve: OpenAI-compatible server for editors
├── tools.py         # bash, files, glob, grep, web_fetch, todos, memory
├── permissions.py   # ask / auto / readonly policy
├── prompt.py        # system prompt, project instructions, memory
├── config.py        # settings and server discovery
└── bench/           # hearth-bench: tasks, the newsdesk project, the runner
```

## Development

Install development dependencies:
```bash
uv sync --dev
```

GitHub Actions runs linting, formatting, type checks, and tests with an 80%
coverage minimum on pull requests and pushes to `main`.

Claude also reviews each pull request (`.github/workflows/claude-review.yml`)
and leaves inline comments on problems it finds, or approves the pull request
if it finds none. Merging into `main` waits for that review: the "Protect
main" ruleset requires its `review` check along with CI and every review thread
resolved, and the "Require an approval" ruleset requires one approval, which
Claude's is enough for. Turn on auto-merge (`gh pr merge --auto --squash`) and
a pull request merges as soon as all of that holds.

The review runs on a Claude subscription through the repository secret
`CLAUDE_CODE_OAUTH_TOKEN`, made with `claude setup-token`. Drafts and
Dependabot's pull requests are skipped, and Dependabot's pull requests don't
need the approval. A pull request that changes `claude-review.yml` is skipped
too, because the action runs only the version on `main`, so it gets no
approval: an admin merges it, bypassing the rule.

Install the Git hooks:
```bash
uv run pre-commit install
```

Run all pre-commit checks manually:
```bash
uv run pre-commit run --all-files
```

Run linting:
```bash
uv run ruff check .
```

Check formatting:
```bash
uv run ruff format --check .
```

Run type checks:
```bash
uv run mypy
```

Run tests:
```bash
uv run pytest
```

Run tests with coverage:
```bash
uv run pytest --cov=hearth --cov-report=term-missing --cov-fail-under=80
```

Run specific test file:
```bash
uv run pytest tests/test_assistant_agent.py
```

Run tests excluding slow tests:
```bash
uv run pytest -m "not slow"
```

## Security

GitHub Actions runs CodeQL analysis and audits the locked Python dependencies on
pushes, pull requests, and weekly. Pull requests also receive a dependency
review, and Dependabot checks Python and GitHub Actions dependencies weekly.
Its minor and patch updates of Python packages turn on auto-merge
(`.github/workflows/dependabot-auto-merge.yml`), so they merge once the
required checks pass; major updates wait for a person.

Every action in the workflows is pinned to a commit, with its version in a
comment (`actions/checkout@3d3c42e… # v7.0.1`), so a tag moved by an action's
owner changes nothing here. Dependabot updates the commit and the comment
together. Its updates to actions wait for a person even when minor: they're
new code that runs with the repository's secrets, such as the Claude review's
token, and Claude's review skips Dependabot's pull requests.

For private repositories, enable GitHub Code Security for CodeQL and the
dependency graph for Dependabot and dependency review in the repository's
security settings. Enable Dependabot alerts and security updates there as well
if you want automatic pull requests for vulnerable dependencies.
