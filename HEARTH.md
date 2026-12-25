# Working on Hearth

This folder is Hearth's own source code: a terminal assistant that runs a local
model on a Ryzen AI NPU through Lemonade Server, or on a GPU through Ollama.

- Code is in `src/hearth`: `cli.py` (terminal), `agent.py` (agent loop),
  `llm.py` (Lemonade and Ollama clients), `chat_templates.py` (Hearth's copy of a GGUF model's chat template), `serve.py` (`hearth serve`), `tools.py`,
  `permissions.py`, `prompt.py`, `memory.py`, `sessions.py` (saved conversations), `voice.py` and `audio.py` (voice) and `config.py`. The benchmark is in
  `src/hearth/bench`. Tests are in `tests`.
- Use `uv` for everything: `uv run pytest -q`, `uv run ruff check .`,
  `uv run ruff format .` and `uv run mypy`.
- Every change to behaviour needs a test.
- Update the wiki's pages in `wiki/` when behaviour or a setting changes, in
  the same pull request. They are published to the GitHub wiki on merge; don't
  edit the wiki on its site. `README.md` is only a landing page.
- Do not commit to `main`. Changes go in through a pull request.
