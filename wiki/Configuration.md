| Variable | Default | Purpose |
|---|---|---|
| `HEARTH_BACKEND` | whichever answers first | `lemonade` or `ollama` |
| `HEARTH_BASE_URL` | probe `localhost` (Lemonade on 13305, then Ollama on 11434), then the same on the Windows host | server URL |
| `HEARTH_MODEL` | `Qwen3.5-4B-NPU` on Lemonade, `bonsai-2:27b` on Ollama | model to use |
| `HEARTH_PERMISSION_MODE` | `ask` | `ask`, `auto` or `readonly` |
| `HEARTH_TEMPERATURE` | `0` | sampling temperature |
| `HEARTH_MAX_TOKENS` | `2048` | reply length limit |
| `HEARTH_CONTEXT_BUDGET` | `16000` on Lemonade, `32000` on Ollama | most tokens of conversation sent per step. See [On a GPU with Ollama](Running-on-a-GPU#how-much-conversation-to-send) for why they differ |
| `HEARTH_TOOL_OUTPUT_CHARS` | `6000` | most characters of a tool's output the model is shown. `hearth -p` takes twice as many of the text piped to it |
| `HEARTH_THINKING` | `off` | `on` lets a thinking model, such as Qwen3.5, think for as long as it likes before it answers. Off, it still thinks, but for less long: a benchmark task took 27.9 s against 34.5 s, with no fewer passed (20 runs each way) |
| `HEARTH_KEEP_ALIVE` | `30m` | Ollama only: how long the model stays loaded after a request. A duration (`30m`, `2h`), seconds, `-1` for as long as Ollama runs, or `default` for Ollama's own 5 minutes. See [On a GPU with Ollama](Running-on-a-GPU) for what it costs |
| `HEARTH_HOME` | `~/.hearth` | memory, history, `mcp.json` and MCP sign-ins |
| `HEARTH_DEBUG_LOG` | off | file to record raw requests and streams, and where an unexpected error happened |

Flags `--backend`, `--model`, `--base-url`, `--mode` and `--cwd` override
these. `--cwd` must name a folder that exists: if it does not, `hearth` and
`hearth serve` stop with "... is not a folder." instead of starting.

## MCP servers

MCP servers are listed in a file, not in variables: `mcp.json` in
`HEARTH_HOME`, in the `mcpServers` shape other clients use. `${VAR}` in it is
read from the environment. See [MCP servers](MCP-Servers) for its keys, and for
the `mcp` extra it needs.
