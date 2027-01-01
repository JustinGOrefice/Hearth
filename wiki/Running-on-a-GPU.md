Without an NPU, Hearth runs on a graphics card through Ollama. Ollama runs
natively in WSL or Linux, so there is no Windows setup and no networking step:

Install Ollama from [ollama.com/download](https://ollama.com/download), then:

```bash
ollama pull bonsai-2:27b
uv sync
uv run hearth --doctor
```

With no `HEARTH_BACKEND` set, Hearth tries Lemonade first and then Ollama, on
`localhost` and then on the Windows host. Set `HEARTH_BACKEND=ollama` to go
straight to Ollama: probing a Windows host where nothing listens can take a
few seconds. On Ollama the default model is `bonsai-2:27b`, which needs about
9.5 GiB of video memory with Hearth's window; [Comparing
models](#comparing-models) below says why it was chosen. `/models` lists what
Ollama has downloaded, and `ollama pull` adds more; a model needs Ollama's
`tools` capability to be of use.

Hearth uses Ollama's own `/api/chat`, not its OpenAI-compatible `/v1`
endpoint. `/v1` cannot set the context window: each request there loaded the
model again with Ollama's default of 4,096 tokens, whatever window it had been
loaded with, and a prompt longer than that was cut without a word. `/api/chat`
takes the window with every request, so Hearth sends
`HEARTH_CONTEXT_BUDGET` + `HEARTH_MAX_TOKENS` + the tools' schemas + a margin
of 768 each time (about 36,400 at the defaults, more with [MCP
servers](MCP-Servers)), the model is loaded once, and
`hearth --doctor` reports it. The terminal and `hearth serve` ask for the same
window, so the model stays loaded when you go from one to the other (#396). On
Ollama the budget is 32,000 unless `HEARTH_CONTEXT_BUDGET` is set, not the
NPU's 16,000; [How much conversation to send](#how-much-conversation-to-send)
below says why. A model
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
can't use until it unloads. `ollama stop <model>` frees it at once.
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
the reason, as it does on Lemonade, unless it is a slip with one reading (a
trailing comma, a stray quote after a number: see
[Keeping steps few and short](Keeping-Steps-Short)), which is put right and
run. The error does not name the tool, so the call goes to the one tool
whose parameters include every key in its text (`command` is `bash`); when no
tool fits, the error stands. `hearth serve`
passes the error on to the editor for its own model, as a guessed call could
be run there; `hearth-agent` asks again like the terminal.

A tool call that reaches `HEARTH_MAX_TOKENS` before it is complete never
arrives as a call on Ollama. In GPU runs on 2026-12-10 it came back in two
forms, and in neither was the model told that its reply had been cut off:

- `bonsai-2:27b`: the reply ended with `done_reason: "length"`, with no text
  and no call. Hearth said "Your reply was empty" twice and gave up.
- `ornith-1.5:9b`: the request ended with `invalid tool call arguments for
  "write_file": unexpected end of JSON input`, and Hearth stopped on the
  error.

Hearth now treats both as a call cut off at the token limit, as on the NPU
(see [Keeping steps few and short](Keeping-Steps-Short)). The reply is first
asked for once more with all the room left in the window, as a cut-off call is
on the NPU and on Lemonade's llama.cpp backend (#125), but with no more than
16,384 tokens (see below), and fewer [on a slow card](#on-a-slow-card).
An empty reply whose thinking used up the limit is not asked for
again. The room is worked out from the larger of Ollama's `prompt_eval_count`
and Hearth's own estimate of the prompt, in case Ollama leaves out of its
count the start of the prompt it kept from the request before. Ollama 0.40.19
counted the whole prompt either way. The error has no token count, so there
the prompt is taken to be one and a half times Hearth's estimate. In 1,914
saved requests of these two models, Ollama's count was up to 1.4 times the
estimate, the most in conversations with a CSV file in them. A prompt of mostly
digits or Chinese can be 1.9 times the estimate or more, so a closer count of
the text is used where it comes to more (#402). Not for gpt-oss, which puts up to
three digits in one token. When the longer
reply is cut off too, or the window has no room for it, the empty reply is
answered with the advice to send less at once, and after three in a row the
request ends with a note that names `HEARTH_MAX_TOKENS`. The error is taken
back as a `write_file` call that was not run, with the same advice; so is an
`error parsing tool call` whose reason is `unexpected end of JSON input`. Five
such calls in a row end the request with the same note.

Two more of Ollama's errors end a reply that held a call, and do not say which
tool it was for. Hearth has no call to give back then, so it tells the model
what happened in a message like one from you, and the model can go on, for
example by writing the file in parts:

- `prediction aborted, token repeat limit reached`: one token came more than
  100 times in a row, and Ollama stopped the reply. It is not asked for again,
  since more room would only repeat it for longer. The model is told to leave
  the repeated part out, or to write a long file a part at a time.
- `XML syntax error on line 2167: unexpected EOF` (the line varies): the model
  ended a call before it was complete. Ollama reads such a call only once the
  model has closed it, so the token limit is not what stopped it: a call cut
  off there is dropped, as above. So this one is not asked for again either:
  with more room, the model would most likely close it at the same place. The
  model is told to send less at once.

After the second such message in a request, the next reply that fails this way
ends it with a note. Messages about dropped calls and empty replies count
towards the two. Any other error of Ollama's still ends the request. As with
the errors above, `hearth serve` passes both on to the editor for its own
model, and `hearth-agent` goes on like the terminal.

A model may say a few words before the call that is cut off. With the error,
that changes nothing. When Ollama drops the call, the reply holds only those
words: `bonsai-2:27b` wrote "I'll write the file in parts. First, the header
and the first batch of functions.", its call was dropped, and Hearth took the
words as the answer. Hearth now treats such a reply as it does the empty one,
if its text and thinking have fewer than 0.8 bytes for each token in Ollama's
`eval_count`, and one with a little thinking and no words too (#402). A token
of text is at least one byte in any language, so such a reply is missing some.
In the runs below the words were 81 to 685 bytes of 2,048-token replies, 0.33 a
token at most, and in the saved runs no whole
answer of more than 20 tokens had less than 2.2. An answer that fills the
limit with text is still an answer, and ends with Hearth's note that it
stopped at the limit and that a higher `HEARTH_MAX_TOKENS` allows longer ones.

The second ask after the error was run in the night after 2026-12-22, with the
same prompts, limit and machine as in the runs below. `ornith-1.5:9b` wrote 5
of 7 files whole with it, and 2 of 7 without it, one run each. 13 of its 30
second asks came back with a whole call. `bank.py`, `guide.md` and
`customers.csv` came whole at the first one, in about a minute each. Where the
calls ran on, it cost time: the three `utils.py` runs took 12 to 23 minutes,
against 3 at most without it, and two of them still did not end with a whole
file. All seven took 62 minutes with it, and 12 without. Going on to ask after
one that brought nothing was worth it at times: 6 of 17 such asks, of both
models, came back with a whole call.

`bonsai-2:27b` wrote 5 of 7 that night, and said no few words before a dropped
call. So five saved conversations in which it had were taken up again at that
reply. It said a few words in four of them, and Hearth asked again each time.
Two came back with the whole file at once. One ran out of room twice, and then
wrote the file in parts. One ended after three such replies, 16 minutes later,
with the note and no file.

Its other two runs that night, `bank.py` and `guide.md`, ended with no file, at
the two errors that name no tool, both in a second ask. The call in `guide.md`
had stopped after 13,395 tokens. Hearth ended the request at these errors then.
No model has been run with the messages it sends now.

Run on 2026-12-22 on an RTX 4080 SUPER with Ollama 0.40.19, with the prompts
of 2026-12-11 at the default 2,048 tokens (#125), `ornith-1.5:9b` never got
the second ask: every call the limit cut short came back as the error, which
Hearth did not ask about again then. `bonsai-2:27b` wrote 3 of 7 files whole
without the second ask, 5 of 7 with all the room left in the window, and 6 of
7 with the room capped at 16,384 tokens. Without the second ask it wrote
`utils.py` a part at a time after two empty replies, and on the other prompts
stopped after three. With all the room, one second ask sent nothing until
Hearth's 600-second request timeout lost the request: Ollama sends nothing of
a call until it is whole, and at the 56 tokens a second `bonsai-2:27b` writes,
a room of 33,800 tokens takes ten minutes to fill. Another came back as one
call of 21,159 tokens with 280 repeated sections. With the cap, 5 of 11 second
asks came back with a whole `write_file` call, of 2,368 to 8,799 tokens in 38
to 149 seconds. The other 6 ran to the cap with nothing, about four and a half
minutes each, and were then answered with the advice to send less. #210's run
at a limit of 600 tokens wrote the same file in 33 seconds without the second
ask and in 306 with it. Each second ask was counted the same in
`prompt_eval_count` as the reply it repeated, though Ollama kept the prompt
and took a fraction of the time over it.

To repeat the `utils.py` runs, use the benchmark's `long-write` task, which
has the same prompt and runs only when named (see [Choosing a
model](Choosing-a-Model)):

```bash
uv run hearth-bench -m bonsai-2:27b,ornith-1.5:9b -t long-write --repeat 3
```

It checks the file for 60 different functions. The summary's `asked again`
column counts the second asks, and the results file has them for each run, as
`longer_replies`. The other prompts of those runs are not in the benchmark.

Run on 2026-12-10 (main at ba31973, three runs per case), the advice reached
both models in all 18 runs, and 12 of them ended with the file written,
against 1 of 18 before (#211). At a 200-token limit neither model could write
the file. `bonsai-2:27b` stopped after two messages, but `ornith-1.5:9b` sent
23 cut-off calls in a row until the step limit, which is why five in a row
now end the request. Five, not three: at 600 tokens `ornith-1.5:9b` wrote
the file in all of 16 runs, after 1, 2 or 3 cut-off calls (5, 8 and 3 runs).

`hearth-bench` with `gpt-oss:20b` on an RTX 4080 SUPER (16 GB), Ollama
0.40.19, each task three times with a 15-step limit, on 2026-12-08:

| Run | First ten | Harder six | `project-*` six | Median s per task (ten / six / project) | Requests that failed |
|---|---|---|---|---|---|
| Before parse errors were handled | 27/30 | 11/18 | 10/18 | 0.9 / 2.5 / 1.5 | 4 |
| After | 27/30 | 12/18 | 11/18 | 1.0 / 4.0 / 1.9 | 0 |

The same model on the NPU passed 27/30 and 6/18, with medians of 50 and 452
seconds (see [Choosing a model](Choosing-a-Model)). On the GPU it read
prompts at about 9,000 tokens/s and wrote at about 150, against about 450 and
10 on the NPU. A single task moved between the two runs (`fix-root-cause`
passed 3 of 3, then 0 of 3; `two-failing-tests` 1 of 3, then 3 of 3), so treat
any one task's result as rough. `count-tests` failed every time: the model
counts the four files `glob` lists as three.

## On a slow card

Ollama sends nothing of a tool call until the call is whole, and Hearth gives
up on a request after 600 seconds with nothing from the server. Below about 27
tokens a second, 16,384 tokens take longer than that: a second ask that ran on
was lost, and no file was written. Below about 34, which leaves a margin, the
second ask now has less room (#402):

- **The room** is what the model can write in four fifths of the timeout. The
  rest is for a model that slows down as its context fills, and for a prompt that
  has to be read again. At 10 tokens a second the room is 4,800 tokens, and at 20
  it is 9,600. A prompt that took more than a fifth of the timeout to read leaves
  less.
- **No second ask** when that is not at least 2,048 tokens more than
  `HEARTH_MAX_TOKENS`. It would take most of the ten minutes to bring little more
  of the call, so the model is told at once to send less. With the usual limit of
  2,048 that is so below 8.5 tokens a second.
- **The speed** is the one Ollama gives with each reply, from the model's last
  reply of 50 tokens or more. Loading a model forgets the speeds, and so does
  Ollama when it loads one again after `HEARTH_KEEP_ALIVE`. Until a model
  has sent such a reply, its speed is not known and the room is as above. That
  includes a first reply that ends in the error, which has no speed with it.

To give long calls more time, set `HEARTH_REQUEST_TIMEOUT` to more seconds. At
1800, a model that writes 10 tokens a second has room for 14,400 tokens, which
takes it 24 minutes. A request that does time out says how long Hearth waited and
names the setting, in the terminal and in VS Code. So does the note that ends a
turn after three cut-off calls in a row, where the time was what left no room. A
higher `HEARTH_MAX_TOKENS` does not help there: the first ask can then time out.

This was checked with a stand-in for Ollama at 5, 10, 20 and 56 tokens a second,
not on a slow card.

## Comparing models

Four models with Ollama's `tools` capability that fit a 16 GB card, each run
through `hearth-bench --repeat 3` three times on an RTX 4080 SUPER, Ollama
0.40.19, at 6b3799a on 2026-12-08, with the 15-step limit the benchmark had
then (see [At Hearth's 25 steps](#at-hearths-25-steps) for the same models
at today's limit). Each run tries every task three times, so a
group of ten tasks scores out of 30. The answers were checked with the counting
fix of #132 (a count a reply cites from a document is not its answer).

| Model | Video memory | First ten | Harder six | `project-*` six | Passed | Median s per task | Failed tool calls |
|---|---|---|---|---|---|---|---|
| `bonsai-2:27b` | 8.5 GiB | 27, 27, 27 | 18, 18, 17 | 17, 18, 18 | 62, 63, 62 | 4.2, 4.7, 4.2 | 0, 0, 0 |
| `ornith-1.5:9b` | 5.8 GiB | 29, 27, 30 | 17, 17, 17 | 18, 16, 16 | 64, 60, 63 | 3.0, 3.5, 3.2 | 0, 2, 4 |
| `mimo-v2.6:9b-q8_0` | 8.9 GiB | 30, 30, 30 | 16, 15, 16 | 18, 17, 18 | 64, 62, 64 | 5.2, 5.0, 5.3 | 5, 10, 7 |
| `gpt-oss:20b` | 11.9 GiB | 30, 30, 29 | 13, 14, 12 | 10, 11, 12 | 53, 55, 53 | 1.8, 1.8, 2.0 | 24, 16, 19 |

Video memory is with the 20,096-token window of the 16,000 budget these runs
used, all of it on the GPU. At the 36,096-token window Ollama had then, it was
9.5, 6.4, 9.4 and 11.9 GiB, still all on the GPU. Passed is out of 66.

All four nearly always pass the first ten. The other twelve tasks are where
they differ, and there `bonsai-2:27b` passed the most in every run (35, 36, 35
of 36; `ornith-1.5:9b` tied it in the first). It never failed a tool call or
hit the step limit, so it is the default on Ollama. Its one steady failure is
`count-calls`: it first says 4 calls, or 5 with the imports, and only then 3.

- `ornith-1.5:9b` is the fastest of the three leaders and the smallest, and a
  good choice beside a game or another large program. Once, asked for a
  function that doesn't exist, it searched the whole disk with `grep -r /`
  until the 120 s timeout stopped it.
- `mimo-v2.6:9b-q8_0` passed the most in all (190 of 198, against 187 for each
  of the two above) but is the slowest, and in `two-failing-tests` it keeps
  calling `edit_file` with the same old and new text.
- `gpt-oss:20b`, the default before, is the fastest by far and writes about
  175 tokens a second against about 105, but it fails more of the harder
  tasks: its edits copy `old_text` wrongly, it looks for a `src` folder that
  isn't there, and it writes `bash` arguments that are not valid JSON.

Every model wrote at about the same speed except `gpt-oss:20b`, so the
differences in time come from how many steps and how many tokens each takes.

### At Hearth's 25 steps

The benchmark used to stop each task at 15 steps, against Hearth's 25, so a
run could pass on its files and still end "Stopped after 15 steps" (#139).
It now runs with Hearth's own limit, and `answered` counts the passes that
ended with an answer. The same four models, `hearth-bench --repeat 3` on all
24 tasks (out of 72), RTX 4080 SUPER, Ollama 0.40.19, the 32,000-token
budget, at 79fbb51 on 2026-12-09:

| Model | Passed | Answered | Hit the step limit | Median s per task | Failed tool calls | Not passed every time |
|---|---|---|---|---|---|---|
| `bonsai-2:27b` | 69 | 69 | 0 | 5.2 | 0 | `count-calls` 0/3 |
| `ornith-1.5:9b` | 67 | 67 | 0 | 3.2 | 1 | `project-retries` 1/3; `config-port`, `project-feeds`, `long-compare` 2/3 |
| `mimo-v2.6:9b-q8_0` | 66 | 65 | 5 | 5.7 | 36 | `two-failing-tests` 0/3, `project-retries` 1/3; `long-report-doc` 2/3 |
| `gpt-oss:20b` | 56 | 56 | 3 | 2.0 | 17 | `project-retries`, `project-page-size`, `long-report-doc` 0/3; `two-failing-tests`, `many-files`, `long-compare` 1/3; `long-file-edit` 2/3 |

Against the same models at 15 steps and the same budget (the 32,000 row of
[How much conversation to send](#how-much-conversation-to-send) and two
`gpt-oss:20b` runs for #115, all checked again with today's code), the
higher limit passed no more tasks, but more of the passes now end with an
answer:

| Model | 15 steps: passed / answered / hit the limit | 25 steps: passed / answered / hit the limit |
|---|---|---|
| `bonsai-2:27b` | 69 / 66 / 3 | 69 / 69 / 0 |
| `ornith-1.5:9b` | 67 / 66 / 3 | 67 / 67 / 0 |
| `gpt-oss:20b` | 57 / 57 / 8 and 58 / 58 / 6 | 56 / 56 / 3 |

At 15 steps `bonsai-2:27b` passed `long-report-doc` all three times on the
file it wrote, but each run ended "Stopped after 15 steps"; at 25 it
finished in 19 to 23 steps and answered. `mimo-v2.6:9b-q8_0` still reached
the limit in all three `two-failing-tests` runs, with 6 to 17 failed
`edit_file` calls in each (the old and new text the same, or old text that
isn't in the file), and `gpt-oss:20b` in all three `project-page-size` runs:
more steps did not help either. Only one run passed at the limit
(`mimo-v2.6:9b-q8_0`, `many-files`).

## How much conversation to send

`HEARTH_CONTEXT_BUDGET` was set to 16,000 for the NPU, where it is a limit on
waiting: the NPU reads the whole conversation again on every step, at about
400 tokens a second. Ollama on an RTX 4080 SUPER read 4,000 to 14,000 tokens a
second, so a larger budget costs little time, and it lets the model keep what
it read early in a long task (#111).

Two models, `hearth-bench --repeat 3` on all 24 tasks (out of 72) at each
budget, RTX 4080 SUPER, Ollama 0.40.19, 15-step limit, 2026-12-08. Trimmed counts the runs
whose conversation had to be cut to fit. The answers were checked with the
fix of #142.

| Budget | `bonsai-2:27b` | `ornith-1.5:9b` | Trimmed runs | Total s (bonsai / ornith) |
|---|---|---|---|---|
| 16,000 | 63 | 66 | 6 / 6 | 841 / 470 |
| 32,000 | 69 | 67 | 0 / 0 | 542 / 542 |
| 60,000 | 69 | 69 | 0 / 0 | 608 / 645 |

At 16,000 the two `long-*` tasks fail: `bonsai-2:27b` passed none of their 6
runs, and `ornith-1.5:9b` 2. Cut down to fit, a conversation loses what was
read first, and `bonsai-2:27b` read the same files again until it ran out of
steps, so it was slower in all as well. From 32,000 on, no run was cut and
both pass the long tasks. 60,000 passed no more for `bonsai-2:27b`, and 2
more for `ornith-1.5:9b`, which is within its spread from run to run: on the
other 22 tasks it passed 64, 62 and 63 of 66 at the three budgets, and
`bonsai-2:27b` 63 each time (it failed `count-calls` in every run, as
before). So the default on Ollama is 32,000, which takes less memory.

The window grows with the budget: `bonsai-2:27b` takes 8.5 GiB at 16,000, 9.5
at 32,000 and 11.3 at 60,000. On a card with less memory, a smaller
`HEARTH_CONTEXT_BUDGET` keeps the model off the CPU.

On Lemonade, a file's older pages are replaced by a note once its pages pass
8,000 characters ([Keeping steps few and short](Keeping-Steps-Short)). On Ollama they
are not. For the day they were (#177), `bonsai-2:27b` failed both `long-*`
tasks in every run, where it had passed 2 of 2 just before
(`hearth-bench -m bonsai-2:27b -t long-report-doc,long-compare --repeat 2`,
RTX 4080 SUPER, Ollama 0.40.19, 2026-12-10, #203). Two whole pages are already
more than 8,000 characters, so it only ever had the newest page of a file: its
largest prompt fell from about 25,000 tokens to 9,400, and it read the same
files again until it was stopped, 50 `read_file` calls in `long-compare`. The
32,000 budget has room for these files whole, which is what it is for.

More tool output did not help. With `HEARTH_TOOL_OUTPUT_CHARS` at 12,000
instead of 6,000, `bonsai-2:27b` passed 69 at both 32,000 and 60,000, the same,
and `ornith-1.5:9b` 66 and 68, against 67 and 69. `ornith-1.5:9b` read each
long file in fewer, larger pieces and then missed the fields `long-compare`
asks for (1 of 6 runs passed, against 5 of 6 at 6,000). It stays 6,000.
