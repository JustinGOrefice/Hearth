`hearth serve` offers the model to any editor that speaks OpenAI's Chat
Completions API. It sits between the editor and Lemonade and cleans up the NPU
stream (see [Notes on the NPU](Running-on-the-NPU)), so the editor gets plain
text, thinking kept apart as `reasoning_content`, and structured tool calls.
It also offers Hearth's own agent as a second model,
[`hearth-agent`](VS-Code#agent-work-in-the-editor).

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
`bonsai-2:27b`, and the window is always Hearth's (36,096 at Ollama's
defaults), so set `maxInputTokens` to 34048. The two token limits must add up to no more
than the model's context window; 30720 + 2048 is the 32,768 Hearth assumes when
Lemonade does not report one. If the terminal assistant or `hearth --doctor`
has loaded the model on Lemonade, its window is 20,096 at the defaults (see
[Keeping steps few and short](Keeping-Steps-Short)), so lower
`maxInputTokens` to 18048; `hearth --doctor` reports the window. A request that sets no temperature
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

## Agent work in the editor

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
