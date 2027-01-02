`hearth serve` offers the model to any editor that speaks OpenAI's Chat
Completions API. It sits between the editor and Lemonade and cleans up the NPU
stream (see [Notes on the NPU](Running-on-the-NPU)), so the editor gets plain
text, thinking kept apart as `reasoning_content`, and structured tool calls.
It also offers Hearth's own agent as a second model,
[`hearth-agent`](VS-Code#agent-work-in-the-editor).

```bash
uv run hearth serve      # prints the URL to give the editor
```

It starts by loading the model, as the terminal does (#396): the one in
`HEARTH_MODEL` or `--model`, with Hearth's [context
window](Keeping-Steps-Short) and room in it for the tools of your [MCP
servers](MCP-Servers). If you set a larger one in Lemonade (`lemonade config set
ctx_size=65536`), it asks for that, as an editor's requests are not cut to
Hearth's budget. On Lemonade, a model already loaded with enough room is left as
it is. Hearth says what it loads, and shows the URL once that is done. A request
sent during the load waits, and is answered after it. If the load fails, Hearth
says why and goes on without it. Ctrl-C ends it at once, also during the load.

If your editor asks for another model than the default, start `hearth serve`
with that one (`--model NAME`). Otherwise the default is loaded for nothing,
and Lemonade downloads it first if it isn't there. Lemonade loads any other
model when a request asks for it, with a window of its own choice, and may
unload the first one for it. It also does that when it has dropped the model
since, or another program has loaded another one: start `hearth serve` again to
have Hearth's window back. On Ollama each request asks for Hearth's window, and a
model that is loaded with another one is loaded again for the first request.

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
      "vision": true,
      "maxInputTokens": 42000,
      "maxOutputTokens": 2048
    }
    ```
4. Pick the model in the chat's model picker.

`id` is the Lemonade model name. On Ollama it is the Ollama name, such as
`bonsai-2:27b`. A request that sets no temperature or token limit gets
`HEARTH_TEMPERATURE` and `HEARTH_MAX_TOKENS`.

`maxInputTokens` decides two things, and with a small window they pull apart
(#306):

- **Whether an image is sent.** VS Code gives everything attached to a message
  about a sixth of the room that is left after its own prompt and tools. It
  leaves out an image that needs more, and crosses out its name in the chat.
  Of six test images in **Ask**, none was sent at 18368. A wide, low strip
  needed about 42000, and the other five 30720 or less.
- **Whether a long chat still fits the model.** For that, the two token limits
  must add up to no more than the model's context window, which
  `hearth --doctor` reports. At the defaults it is about 20,400 for the model that
  `hearth serve` loads on Lemonade (see
  [Keeping steps few and short](Keeping-Steps-Short)), which makes
  `maxInputTokens` 18368, and about 36,400 on Ollama, which makes it 34368. If
  Lemonade reports none, Hearth assumes 32,768.

The 42000 above is for images. With it VS Code lets a chat grow past the
model's window, and what happens then hasn't been tried, so start a new chat
before one gets long. If you attach no images, use 18368 on the NPU. For images,
[`hearth-agent`](#agent-work-in-the-editor) is the better choice: Hearth
shortens a long chat itself.

On the NPU a chat stops fitting much sooner than the window says: the
model's server reads only the last 4,096 tokens of a prompt (`Qwen3.5-4B-NPU`),
and says nothing (#380). Past that the model misses the start of the request,
where VS Code's own prompt is. Hearth passes this entry's requests on as the
editor sent them, so it can't shorten them. `hearth-agent` cuts the start of
the conversation to stay under the limit, and says when a request is still over.

`"vision": true` lets you attach an image to a message.
`Qwen3.5-4B-NPU`'s server reads at most 4,096 tokens of a prompt, less than an
editor's own prompt may need with an image. So the model reads each image on its own first,
with your message, as in the terminal (see [Images](Using-Hearth#images)). The
reading shows as thinking, and the request goes on with it in the image's
place (#306). That can take a minute or two on the NPU. VS Code sends the
whole chat again with each message, so Hearth keeps what was read in the 64
images used most recently while it runs, and an image already asked about is
not read again. It is for a new question with the same image attached.

With this entry the model can't look at an earlier image again: the
`view_image` tool is Hearth's own, and here the editor supplies the tools. A
follow-up is answered from the reading. In 2 of 6 in a test, the model first
said that it can't view images, and then described the picture from the
reading. `hearth-agent` has the tool, so use that to ask more about a picture.

An image must come in the request, as a `data:` URL, which is how VS Code
sends one, and be a PNG, JPEG, GIF, WebP or BMP. Anything else gets an error
that says why. When you carry on in the same chat, the model gets only that
image's name, such as `[image: image 1]`. Any other model gets an image as the
editor sent it, so set `"vision": false` for one that reads none.

With this entry the editor runs its own agent loop and tools, so Hearth's
tools, permissions, memory and nudges are not used, and the benchmark results
above do not carry over. Plain chat (VS Code's **Ask**) works. VS Code's own
**Agent** mode mostly does not: its prompt and tool list are much larger than
Hearth's. With a limit that fits the model's window, VS Code stops with "static
system messages and tool definitions exceed this model's context budget" before
it sends anything. With 42000 it hasn't been tried, so stay in **Ask**.

A tool call that Hearth can't read is left out of the reply (#504). VS Code
1.151.1 would mostly take it as a call without arguments, and run a tool that
needs none with its defaults. The reply has a note in its place, which the model
sees too once VS Code sends the chat again:

```
(The call to `run_tests` was not run, as Hearth could not read it: `arguments must be a JSON object`.)
```

Other calls in the same reply still go to the editor. Beside another call, one
whose tool's name Hearth can't read gets no note. Nor does a call cut off by the
token limit, which is left out too: that reply ends with `length`.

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
  "vision": true,
  "maxInputTokens": 60000,
  "maxOutputTokens": 2048
}
```

Pick it in the model picker and stay in **Ask**: the tools run in Hearth, so
the editor needs none (hence `"toolCalling": false`). It uses `HEARTH_MODEL`,
or the `--model` that `hearth serve` was started with.

`maxInputTokens` is far above the model's window here, so that VS Code sends
the images you attach. It needn't fit the window: Hearth leaves out the
editor's prompt and trims the chat itself.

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
  Git. `write_file` doesn't replace a file whose name is not valid UTF-8 (see
  [Using Hearth](Using-Hearth), #422).
  An MCP server's tool that would ask in the terminal is refused, and
  the chat says why: one in `always_ask`, and once an email is read, every
  one that acts (see [After someone else's
  text](MCP-Servers#after-someone-elses-text), #339). A run made again from
  the chat's text, once the one before is no longer kept, holds them back
  too: the step lines of the earlier replies show the email was read.
- **A chat's next message carries on the same run.** The editor sends the
  conversation back as text, without the tool output. So after each reply
  Hearth keeps the run, with its tool results, and when the next request is
  the same conversation plus one new message, it goes on from there instead
  of reading the same files again. Spacing is ignored when comparing, and so
  are images and the editor's own prompt. If an earlier message was edited, a reply asked
  for again, or the chat is a new one, the request starts a new run. Hearth
  keeps the 4 most recently used chats, each for 30 minutes after its last
  message, and trims their history at `HEARTH_CONTEXT_BUDGET` as the terminal
  does, or sooner, to keep under the NPU server's prompt limit (see [Notes on
  the NPU](Running-on-the-NPU)). The chat says when a request was over it
  anyway. The server log says when a request carried on a conversation.
- **The editor's prompt, tools, temperature and token limit are left out.**
  So are the notes VS Code writes around each message: the time, and reminders
  for its own agent with a listing of the workspace. They cost about 500
  tokens for every turn of the conversation. What you attach to a message,
  such as a file, is passed on.
- **A reminder that has come due shows below the reply**, in a quoted line of
  its own (#397). It shows in the default mode too, though setting one needs
  `--mode auto`. It comes with the reply to your next message, not before: to
  see it on time, run the [watcher](Using-Hearth#reminders-and-timers). The model
  doesn't see it.
  Each reminder shows once, so Hearth gives it only to a message you wrote in
  VS Code's chat. It waits for the next one, or the next chat in a terminal,
  when VS Code asks for something of its own, such as a title for the chat,
  and when the request comes from a script, another editor or for another
  model. It also waits when you send a message while a reply is still running,
  and after VS Code has summarized a long chat. If you stop the reply just as the
  reminder comes, it can show twice.
- **An image attached to a message goes to the agent**, so the entry sets
  `"vision": true`. On `Qwen3.5-4B-NPU` each image is read on its own
  first, as in the terminal (see [Images](Using-Hearth#images)): the chat
  says so, and the reading shows as thinking. In the terminal a question
  about a picture took 41 to 138 s that way on the NPU. An image must come
  in the request, as a `data:` URL: one at an `https://` address, or one
  that isn't a PNG, JPEG, GIF, WebP or BMP, gets an error. So does what
  `/image` refuses in the terminal: a WebP for one of Lemonade's GGUF
  models, and images that together take more than half of the
  [context budget](Configuration) in one message. The error says why. The
  model isn't asked, and the run is kept, so the message sent again with
  other images carries on from there. A chat that carries on keeps an
  earlier image for the next message only, as the terminal does, and on the
  NPU keeps what was read in it; a new run has only its name, such as
  `[image: image 1]`. On the NPU the model can look at an earlier image
  again with its `view_image` tool, in a new run too if the editor sends the
  image back with the chat. If `hearth serve` runs a model that reads no images,
  set `"vision": false`. With `true`, that model gets only an image's name,
  and Hearth doesn't say so in the chat. It goes by the server's list of
  models here: where the list doesn't say, or can't be read, the image is
  sent.
- **It only answers requests made on the same computer**, even when `--host`
  makes the server listen on the network.
