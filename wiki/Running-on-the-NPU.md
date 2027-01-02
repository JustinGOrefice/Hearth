Measured on a Ryzen AI 9 365 with `Qwen3-4B-Instruct-2507-NPU`: about 450
tokens/s prefill and 10 tokens/s generation, so a multi-step task takes a
minute or so. The backend reads the whole conversation again on every step
(with `Qwen3.5-4B-NPU`, three steps in a row of about 1,700 tokens each took
4.4 s to the first token), so a step costs about 15 s and everything left in
the conversation is paid for again on each later step.
[Keeping steps few and short](Keeping-Steps-Short) is how Hearth
deals with that. Lemonade's NPU backend also has some quirks the client
handles:

- It streams tool calls as `<tool_call>` text before the structured call, so
  that text is hidden. Thinking that names `<tool_call>` is shown once its
  `</think>` comes: it used to hide the rest of the thinking, and the answer
  after it (#508).
- It sends the structured call after `finish_reason`, so streams are read
  through to `[DONE]`.
- It repeats the last token in the final chunk, which the client removes.
- Models write tool calls in different formats: JSON in `<tool_call>` (Qwen3),
  XML-style `<function=...>` (Qwen3.5) or OpenAI's Harmony (gpt-oss). The
  client reads all three, and moves streamed `</think>` thinking out of the
  reply. Only a reply that starts with `<think>`, or one from Qwen3.5, whose
  template opens the thinking itself, has thinking: a `</think>` anywhere
  else is text, such as a `grep` for it while working on Hearth's own code
  (#88). So are Harmony's markers in the reply of a model not named `gpt-oss`,
  unless the reply begins as Harmony does: an example call in an answer about the
  format was run (#492). An XML-style
  value has no quotes to tell text from a number, so it
  is read as the type the tool declares: `20` for a line number is a number,
  and the content of a file stays text even when it is JSON (it used to be
  written as Python's `{'debug': True}`). Where a tool takes text or a list,
  as Home Assistant's `domain` does, a value written as a JSON list is a list,
  and the same goes for an object (#256).
- Qwen3.5 does not escape `</parameter>` or `</function>` inside a value, and
  a file holding either was written cut short while the tool reported
  success. A `</parameter>` now closes a value only before the next
  parameter or the end of the call, and a `</function>` closes a call only
  before the next call or the end of the block. A `</tool_call>` ends the
  block only after one of those two, so a file or a `grep` that holds it is
  read whole (#490). A call whose text still
  cannot be split into parameters, or that gives a parameter twice or one its
  tool does not have, is sent back as unreadable, with every other call in its block, instead of being
  run with part of a value (#103). The error names the parameter the tool
  does not have and lists the ones it does. When no value comes before that
  parameter, as when it is the first of the block's first call, it cannot be
  part of a value, so the error says only that, and asks for the call again
  with the tool's own names (#257). A model's usual name for a
  parameter is not unknown: Qwen3.5 writes `file_path`, `old_content` and
  `new_content`, and `length` for `limit`, and these (with `old_string` and
  `new_string`) are read as Hearth's names, with a note for the model. Taken
  for unreadable, its `edit_file` was refused and sent again until it gave
  up, and `long-file-edit` fell from 9 of 10 to 0 of 10 (#58). A range of
  lines is not unknown to `read_file` either: Qwen3.5's `offset_start` and
  `offset_end` are read as `offset` and `limit`, as gpt-oss's `line_start`
  and `line_end` are.
- A value can also hold a whole example call, as a file about tool calls
  does. Where the real call ends then can't be told, so it is sent back, and
  no example in it is run. It used to be run with the value up to the
  example's end, and the next example in the file ran as a call of its own.
  The same goes for a call that lacks a closing tag when more follows it in
  the reply, since its `</tool_call>` may be text in the value (#490). In a
  call written as JSON, a string that holds such tags is read whole.
- Qwen3.5 sometimes opens a parameter with its bare name (`<path>` for
  `<parameter=path>`), which Lemonade drops, so `read_file` arrived with no
  path. A call with no `<parameter=` is read by the names the tool declares
  instead, and each value ends only at its closing tag, before another tag
  opens or the call ends, so tags in a file's content stay text. A call with
  text left over, or a name given twice, is sent back (#490).
- Qwen3.5 has also written each parameter as an attribute with no closing
  tag (`<parameter=file_path="inventory.py"`), and a whole call as Python in
  a `<tool_call>` it never closed (`edit_file(file_path="inventory.py",
  old_text="...", new_text="...")`). The first was read as `edit_file` with
  no arguments and refused as a value that may hold a closing tag; the second
  as no call at all, so the reply looked empty (#224). Both are read now
  where they can be read only one way. An attribute's value must be in double
  quotes, with no quote mark or backslash inside, and the call must end with
  `</function>`; a call that writes some parameters so and some as
  `<parameter=name>value</parameter>` is not read. A Python call must be the whole block and name one of the
  tools, with every argument given once, by a name the tool has, as a
  string, number, `True`, `False`, `None`, or a list or dict of those. Its
  strings may not hold a backslash or run together (`"a" "b"`). A value with
  `\n` or `\"` in it may be meant as written or as an escape, and one with a
  quote mark in it can end early and leave the rest looking like another
  parameter, so such a call is sent back with an error that says what was
  seen. The error asks
  for `<parameter=name>value</parameter>` pairs (attributes) or for the call
  format the model was given (Python). The usual permission check applies,
  and `file_path` and the other usual names are read as Hearth's.
- It drops tool calls from earlier assistant messages, which gpt-oss's chat
  template rejects, so for gpt-oss the history is sent with tool results as
  plain messages.
- It reads only the last so many tokens of a prompt, whatever window the model
  was loaded with, and says nothing (#380): 4,096 for `Qwen3.5-4B-NPU` and
  `Qwen3-4B-Instruct-2507-NPU`, 2,048 for `Phi-4-NPU` and `gpt-oss-20b-NPU`. A
  request starts with the tool list and Hearth's instructions, so a longer one
  loses those first. With a request of 6,700 tokens, the default model said it
  couldn't set timers, and no longer knew the date or what it remembered about
  the user. The `prompt_tokens` it reports still count the whole prompt.
  Hearth asks the model's own server for the limit (Lemonade's `/health` gives
  its address) and makes room by cutting the start of the conversation instead.
  With `Qwen3.5-4B-NPU`, the tools and instructions take about 2,400 of the
  4,096 tokens, so about 1,500 are left for the conversation. When that is not
  enough, Hearth cuts what came before your latest message. Long tool results
  lose their start first, and then the oldest messages and steps go. The newest
  result keeps its end, as your next message is often about it. A long message
  keeps its end too, marked with "…", so "continue" works after a long answer,
  but the model no longer knows how that answer began. Hearth tells you the
  first time it leaves out a message or a step.
  A long `HEARTH.md` is cut too (#448). It gets at most half of what the tools
  and the rest of the instructions leave, so that the conversation has the other
  half. Hearth keeps the start of the file, where it can up to the end of a
  sentence or a list item, so put what matters most first. Of a file of 4,000
  characters, about 3,200 went in with no MCP servers, about 1,000 with the
  benchmark's home server, about 500 with home and calendar, and none with home,
  calendar and mail. With any of these servers a longer conversation still goes
  over the limit, as it gets 1,000 tokens at least, and the start of the tool
  list is then lost.
  When the terminal starts, after `/model` and in `hearth --doctor`, Hearth says
  how much of the file the model gets, and how much each server's tools take.
  `hearth -p` says it too when it cuts the file. VS Code's chat doesn't. To make
  room, name only the tools you need under
  [`tools`](MCP-Servers#what-each-step-costs) in `mcp.json`. For `Phi-4-NPU` and
  `gpt-oss-20b-NPU` the file is not cut: see below.
  Your latest message and the work since then are not cut for this, and about
  300 tokens of what came before them stay. So a task that reads a few files
  still goes over the limit. Then the start of the request is lost: the tool
  list first, and then the instructions. Hearth says so once a turn, with how
  many tokens the model missed. Only when the latest turn is over the limit by
  itself does Hearth cut its results and steps, oldest first, as the server
  would cut your message otherwise.
  Hearth counts the tokens itself for this, by what Qwen's tokenizer makes of
  words, digits and punctuation, and keeps 8% to spare: in 1,191 real requests,
  none that it took to fit was over. Chinese, Japanese, Korean and Vietnamese are
  counted somewhat too high, so less of a conversation in them is sent.
  The calls in earlier replies are left out, as the server doesn't read them.
  The model's server listens only on 127.0.0.1, so from WSL
  or another computer Hearth uses the limits above, and 2,048 for any other
  NPU model. The 2,048 of `Phi-4-NPU` and `gpt-oss-20b-NPU` is about what
  Hearth's tools and instructions take by its count. (`gpt-oss-20b-NPU` writes
  tools more briefly: a first request came to about 1,400 with its tokenizer.)
  Hearth trims only for the window there, and leaves `HEARTH.md` whole, so longer
  requests lose their start. It says so when the terminal starts, after `/model`
  and in `hearth --doctor`. It says the same when the tools of MCP servers leave a conversation
  less than 1,000 tokens: it gets 1,000 all the same.
- Large models need the current NPU driver. With a May 2025 driver, Phi-4 and
  gpt-oss-20b failed to load with "Not enough video memory".

Temperature defaults to 0. In testing, the model made real tool calls 9 of 9
times at 0, and 6 of 9 at 0.3.
