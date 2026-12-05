# Greenfield

A personal assistant that runs entirely on your own computer. It chats in the
terminal, reads and edits files, runs commands, fetches web pages, keeps a
checklist and remembers your preferences, using a local model on an AMD Ryzen AI
NPU served by [Lemonade Server](https://lemonade-server.ai). Nothing leaves the
machine unless you ask it to fetch a URL.

## Quick start

1. Install Lemonade Server on Windows and download an NPU model. The default is
   `Qwen3-4B-Instruct-2507-NPU`:
    ```powershell
    lemonade pull Qwen3-4B-Instruct-2507-NPU
    ```

2. From WSL, let Linux reach Lemonade on Windows' `localhost`. Add this to
   `C:\Users\<you>\.wslconfig`, then run `wsl --shutdown` in PowerShell and
   reopen WSL:
    ```ini
    [wsl2]
    networkingMode=mirrored
    ```
   (Skip this step if you run Greenfield natively on Windows.)

3. Install and check the setup:
    ```bash
    uv sync
    uv run greenfield --doctor
    ```

4. Start chatting:
    ```bash
    uv run greenfield                      # interactive
    uv run greenfield -p "summarize README.md"   # one prompt, then exit
    ```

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

**Permissions.** In `ask` mode (the default), reads run freely. File writes,
commands that can change things, web requests and saving to memory ask first:
answer `y`, `n`, or `a` to allow that tool for the rest of the session. For
`bash`, `a` covers one program (or one subcommand, such as `git commit`), and
never a command that chains, pipes, redirects or nests others. `auto` runs
everything; `readonly` refuses all changes. Commands such as `rm -rf /` or
`mkfs` are always blocked, but that list is a last-resort safety net, not a
sandbox: use `auto` only in folders you can afford to lose.

**Project instructions.** If the working folder has a `GREENFIELD.md`,
`AGENTS.md` or `CLAUDE.md`, the first one found goes into the system prompt.

**Memory.** Facts saved with the `remember` tool live in
`~/.greenfield/memory.md` and load in every session. Edit or delete the file
freely.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GREENFIELD_BASE_URL` | probe `localhost:13305`, then the Windows host | Lemonade URL |
| `GREENFIELD_MODEL` | `Qwen3-4B-Instruct-2507-NPU` | model to use |
| `GREENFIELD_PERMISSION_MODE` | `ask` | `ask`, `auto` or `readonly` |
| `GREENFIELD_TEMPERATURE` | `0` | sampling temperature |
| `GREENFIELD_MAX_TOKENS` | `2048` | reply length limit |
| `GREENFIELD_HOME` | `~/.greenfield` | memory and history |
| `GREENFIELD_DEBUG_LOG` | off | file to record raw requests and streams |

Flags `--model`, `--base-url`, `--mode` and `--cwd` override these.

### Notes on the NPU

Measured on a Ryzen AI 9 365 with `Qwen3-4B-Instruct-2507-NPU`: about 450
tokens/s prefill and 10 tokens/s generation, so a multi-step task takes a
minute or so. Lemonade's NPU backend has some quirks the client handles:

- It streams tool calls as `<tool_call>` text before the structured call, so
  that text is hidden.
- It sends the structured call after `finish_reason`, so streams are read
  through to `[DONE]`.
- It repeats the last token in the final chunk, which the client removes.

Temperature defaults to 0. In testing, the model made real tool calls 9 of 9
times at 0, and 6 of 9 at 0.3. Small models also sometimes say "Let me read the
file" and stop; the agent nudges them to continue, at most twice per request.

Larger NPU models such as `gpt-oss-20b-NPU` may handle harder tasks. Switch with
`/model`.

## Project structure

```
src/greenfield/
├── cli.py           # terminal interface, slash commands, --doctor
├── agent.py         # agent loop, context trimming, nudges
├── llm.py           # Lemonade streaming client and NPU stream fixes
├── tools.py         # bash, files, glob, grep, web_fetch, todos, memory
├── permissions.py   # ask / auto / readonly policy
├── prompt.py        # system prompt, project instructions, memory
└── config.py        # settings and Lemonade discovery
src/mnist_classifier/  # the original MNIST example (optional)
```

## The MNIST example

The original TensorFlow MNIST classifier is still here as an optional extra:

```bash
uv sync --extra mnist
uv run mnist-train
```

Its tests are skipped when TensorFlow isn't installed.

## Development

Install development dependencies:
```bash
uv sync --dev
```

GitHub Actions runs linting, formatting, type checks, and tests with an 80%
coverage minimum on pull requests and pushes to `main`.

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
uv run pytest --cov=greenfield --cov-report=term-missing --cov-fail-under=80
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

For private repositories, enable GitHub Code Security for CodeQL and the
dependency graph for Dependabot and dependency review in the repository's
security settings. Enable Dependabot alerts and security updates there as well
if you want automatic pull requests for vulnerable dependencies.
