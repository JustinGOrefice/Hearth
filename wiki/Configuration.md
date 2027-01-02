| Variable | Default | Purpose |
|---|---|---|
| `HEARTH_BACKEND` | whichever answers first | `lemonade` or `ollama` |
| `HEARTH_BASE_URL` | probe `localhost` (Lemonade on 13305, then Ollama on 11434), then the same on the Windows host | server URL. A value that is not an http or https URL, such as one with a typo in the port, stops Hearth at start-up |
| `HEARTH_MODEL` | `Qwen3.5-4B-NPU` on Lemonade, `bonsai-2:27b` on Ollama | model to use |
| `HEARTH_PERMISSION_MODE` | `ask` | `ask`, `auto` or `readonly` |
| `HEARTH_TEMPERATURE` | `0` | sampling temperature |
| `HEARTH_MAX_TOKENS` | `2048` | reply length limit |
| `HEARTH_CONTEXT_BUDGET` | `16000` on Lemonade, `32000` on Ollama | most tokens of conversation sent per step. See [On a GPU with Ollama](Running-on-a-GPU#how-much-conversation-to-send) for why they differ |
| `HEARTH_TOOL_OUTPUT_CHARS` | `6000` | most characters of a tool's output the model is shown, and of the text piped to `hearth -p` |
| `HEARTH_THINKING` | `off` | `on` or `off` (also 1/0, true/false, yes/no); any other word stops Hearth at start-up with an error that names the setting. `on` lets a thinking model, such as Qwen3.5, think for as long as it likes before it answers. On the NPU, `Qwen3.5-4B-NPU` thinks either way: in #42 off took 27.9 s a benchmark task against 34.5 s on, with no fewer passed (20 runs each way), and in #263 it made no difference, 85 of 111 passed both ways at 54 s and 55 s a task. On Lemonade's llama.cpp backend, off means no thinking at all. Turn it on for `Qwen3.5-9B-GGUF`, which passed 108 of 111 with it against 98 without, but not for `Qwen3.5-4B-GGUF`, which passed 94 both ways and took 32 s a task on against 18 (see [Choosing a model](Choosing-a-Model#gguf-models-on-the-graphics-chip)) |
| `HEARTH_KEEP_ALIVE` | `30m` | Ollama only: how long the model stays loaded after a request. A duration (`30m`, `2h`), seconds, `-1` for as long as Ollama runs, or `default` for Ollama's own 5 minutes. See [On a GPU with Ollama](Running-on-a-GPU) for what it costs |
| `HEARTH_REQUEST_TIMEOUT` | `600` | how many seconds Hearth waits while the model server sends nothing, at most 86400 (a day). A request that waits longer ends with an error that gives the time and names this setting. It holds for every request, loading a model included. Raise it for a slow card: Ollama sends nothing of a tool call until the call is whole, so a long file can take more than ten minutes. See [On a slow card](Running-on-a-GPU#on-a-slow-card) |
| `HEARTH_SAVE_SESSIONS` | `on` | `on` or `off` (also 1/0, true/false, yes/no); any other word stops Hearth at start-up with an error that names the setting. `off` stops saving conversations for `hearth -c` and `--resume`. Saved ones can still be resumed. See [Using Hearth](Using-Hearth#picking-a-conversation-up-again) for what they hold |
| `HEARTH_COMBAT` | `off` | `on` has replies swear, joke and roast you. `/combat` turns it on or off in a chat. See [Using Hearth](Using-Hearth) for what stays clean |
| `HEARTH_HOME` | `~/.hearth` | memory, reminders, history, saved conversations (`sessions`), `mcp.json`, MCP sign-ins, the [voice](Voice) models (`voice`) and copies of GGUF models' chat templates (`chat-templates`, see [Choosing a model](Choosing-a-Model#gguf-models-on-the-graphics-chip)) |
| `HEARTH_SEARCH_URL` | off | a [SearXNG](#web-search-with-searxng) instance, such as `localhost:8888`, for the `web_search` tool. Unset, the tool is not offered; a value that is not an http or https URL stops Hearth at start-up |
| `HEARTH_DEBUG_LOG` | off | file to record raw requests and streams, and where an unexpected error happened |

Flags `--backend`, `--model`, `--base-url`, `--mode` and `--cwd` override
these. `--cwd` must name a folder that exists: if it does not, `hearth` and
`hearth serve` stop with "... is not a folder." instead of starting.
`--voice` starts a chat with [voice](Voice) on, and `--combat` turns combat
mode on.

## MCP servers

MCP servers are listed in a file, not in variables: `mcp.json` in
`HEARTH_HOME`, in the `mcpServers` shape other clients use. `${VAR}` in it is
read from the environment. See [MCP servers](MCP-Servers) for its keys, and for
the `mcp` extra it needs.

## Web search with SearXNG

`web_search` looks things up through [SearXNG](https://docs.searxng.org), a
metasearch engine you run yourself. Without it Hearth can only fetch a page
whose URL it already has. Start one in Docker:

```bash
docker run --name searxng -d -p 8888:8080 -v "./searxng/:/etc/searxng/" docker.io/searxng/searxng:latest
```

SearXNG answers only in HTML until JSON is turned on. In the
`./searxng/settings.yml` the first start wrote, add `json` to the formats, then
`docker restart searxng`:

```yaml
search:
  formats:
    - html
    - json
```

Then point Hearth at it:

```bash
export HEARTH_SEARCH_URL=localhost:8888
```

If JSON is still off, `web_search` fails with "refused a JSON search (HTTP
403)". **What leaves the machine:** the search query. SearXNG passes it on to
search engines such as Google and Bing, without your IP address or cookies,
but the words themselves still reach them. In `ask` mode Hearth asks before
each search and says where the query goes.
