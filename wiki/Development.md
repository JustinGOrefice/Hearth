## Project structure

```
src/hearth/
├── cli.py           # terminal interface, slash commands, --doctor
├── agent.py         # agent loop, context trimming, nudges
├── llm.py           # Lemonade and Ollama streaming clients, NPU stream fixes
├── serve.py         # hearth serve: OpenAI-compatible server for editors
├── tools.py         # bash, files, glob, grep, web_fetch, web_search, todos, memory, reminders
├── line_search.py   # the lines that match a pattern, for grep, in a process that can be stopped
├── documents.py     # the text of PDF, Word, Excel and PowerPoint files, for read_file
├── images.py        # images attached to a message, for models that read them
├── permissions.py   # ask / auto / readonly policy
├── prompt.py        # system prompt, project instructions, memory
├── memory.py        # the remembered facts in memory.md: read, add, remove
├── sessions.py      # saved conversations, for hearth --continue and --resume
├── reminders.py     # reminders.json, and reading "tomorrow 9am" or "every weekday at 9"
├── notify.py        # desktop notifications for hearth reminders --watch
├── times.py         # the dates and times in a call, in words, for the question before it
├── voice.py         # voice in the chat: a reply made speakable, the models' download, listening and speaking
├── audio.py         # recording from the microphone and playing to the speakers (voice extra)
├── config.py        # settings and server discovery
├── mcp_config.py    # mcp.json: MCP servers, ${VAR}, starting them
├── mcp_tools.py     # an MCP server's tool as a Tool: names, schemas, results, and a server's question as a form
├── short_ids.py     # short names for the long ids in MCP servers' results
├── mcp_client.py    # the bridge: one event loop thread holding every server (mcp extra)
├── mcp_auth.py      # OAuth: token storage, the login page and redirect (mcp extra)
└── bench/           # hearth-bench
    ├── run.py       # the runner and its comparison table
    ├── tasks.py     # the tasks, each with its checker
    ├── project.py   # newsdesk, the project the project-* tasks work in
    ├── longer.py    # a larger newsdesk, for tasks that fill the conversation budget
    ├── web.py       # a made-up web, for tasks that search
    ├── fake_mcp.py  # a fake MCP server, for the notes, calendar, email and house tasks (mcp extra)
    ├── long_ids.py  # a script: how often a model moves the right event when its id is long
    └── pdf.py       # makes small PDFs, for the tasks and the tests
```

## Tests and checks

Install development dependencies, with every optional extra:
```bash
uv sync --dev --extra all
```

The MCP tests (`tests/test_mcp_servers.py`) run servers written with the SDK's
own classes (`tests/mcp_servers.py`): over stdio, over Streamable HTTP on a
local port, and behind a fake OAuth authorization server.
`tests/test_mcp_comes_back.py` stops and restarts such servers. Without the
`mcp` extra both are skipped. A new optional extra joins `all` in
`pyproject.toml`, and CI installs `all`. Only `mcp_client.py`, `mcp_auth.py` and the
benchmark's `fake_mcp.py` import the SDK; the rest of Hearth works without it.

The voice tests (`tests/test_voice.py`) need no microphone, speakers or
models: they hand in stand-ins for sounddevice, Parakeet, Phonon and the
download. Only `voice.load_sounddevice` imports sounddevice, and
`tests/conftest.py` puts a refusal in its place for every test, so no test
needs PortAudio. Only `audio.py` needs numpy at import, and it takes
sounddevice as an argument; `voice.py` imports the extra's packages inside the
functions that use them. Without the voice extra, `tests/test_voice.py` is
skipped as a whole, since it needs numpy.

GitHub Actions runs linting, formatting, type checks, and tests with an 80%
coverage minimum on pull requests and pushes to `main`. That job, `Lint, types,
tests`, runs on Linux. A second one, `Tests on Windows`, runs the tests there as
well, with Git Bash as the `bash` the tools find. The tools print a path
inside the working folder with `/` on every system (`pkg/b.py`, not
`pkg\b.py`, which bash reads as `pkgb.py`), so a test can compare it with
`/`. Give `write_text` an `encoding` for text outside ASCII.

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

On Windows, only an administrator, or an account with Developer Mode on, may
make a symbolic link. For any other account, the tests that make one are
skipped. CI's runner is an administrator, so CI runs them.

Run tests with coverage:
```bash
uv run pytest --cov=hearth --cov-report=term-missing --cov-fail-under=80
```

Run specific test file:
```bash
uv run pytest tests/test_assistant_agent.py
```

## Security checks

GitHub Actions runs CodeQL analysis (its security and quality queries), audits
the locked Python dependencies and scans every commit for secrets with gitleaks
on pushes, pull requests, and weekly. The gitleaks pre-commit hook makes the
same scan before a commit. Pull requests also receive a dependency
review, and Dependabot checks Python and GitHub Actions dependencies weekly.
Its minor and patch updates of Python packages turn on auto-merge
(`.github/workflows/dependabot-auto-merge.yml`), so they merge once the
required checks pass; major updates wait for a person. So do updates to
voice's `ptts` and `onnx-asr`, security fixes included, which come one per pull
request: CI tries voice only with stand-ins, so someone has to listen (#168).

Every action in the workflows is pinned to a commit, with its version in a
comment (`actions/checkout@3d3c42e… # v7.0.1`), so a tag moved by an action's
owner changes nothing here. Dependabot updates the commit and the comment
together. Its updates to actions wait for a person even when minor: they're
new code that runs with the repository's secrets, such as the Claude review's
token, and Claude's review skips Dependabot's pull requests.

The rules on `main` are kept in `.github/rulesets/`. `code-scanning.json`,
`protect-main.json` and `require-approval.json` are the same files as in the
owner's other repositories, so every repository requires the same checks by
the same names: `Lint, types, tests`, `Audit dependencies`, `Secret scan`,
`Review dependencies`, `Analyze code` and Claude's `review`.
`repository-checks.json` holds what only Hearth requires, `Tests on Windows`.
A job's name in a workflow is the check's name, so renaming a job blocks
merges until the ruleset on GitHub is changed too. GitHub doesn't read these
files: after changing one, apply it in the repository's settings under
Rules, or with the REST API.

For private repositories, enable GitHub Code Security for CodeQL and the
dependency graph for Dependabot and dependency review in the repository's
security settings. Enable Dependabot alerts and security updates there as well
if you want automatic pull requests for vulnerable dependencies.
