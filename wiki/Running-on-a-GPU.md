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
seconds (see [Choosing a model](Choosing-a-Model)). On the GPU it read
prompts at about 9,000 tokens/s and wrote at about 150, against about 450 and
10 on the NPU. A single task moved between the two runs (`fix-root-cause`
passed 3 of 3, then 0 of 3; `two-failing-tests` 1 of 3, then 3 of 3), so treat
any one task's result as rough. `count-tests` failed every time: the model
counts the four files `glob` lists as three.
