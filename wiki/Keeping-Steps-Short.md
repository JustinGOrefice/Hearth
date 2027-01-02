Small models waste steps in a few regular ways, and the agent handles each:

- **Stopping early.** A reply that only announces a step ("Let me read the
  file"), or an empty one, gets a nudge to continue, at most twice per request.
  A reply that held nothing but a `<tool_call>` no call could be read from
  looks empty too, since that text is hidden. It is told its call could not
  be read, not that it was empty (#224). A reply that ends with a question,
  or with an offer that waits for the user ("let me know and I'll try
  that", "tell me which one", "if you'd like"), is an answer and gets no
  nudge. Nudged after such an offer, `ornith-1.5:9b` wrote that the task was
  not finished, and after a second nudge turned on the garage light it had
  only offered to (#240). So is one whose step waits on the user acting
  first: "Run `hearth mcp login calendar` to reconnect, and I'll pull up
  tomorrow's schedule", "once you've signed in, I'll …". Nudged after that
  one, `bonsai-2:27b` made calls that could not help, then gave the same
  advice again (#295). "Don't let me down" is said to the user too: nudged
  after it in combat mode, `Qwen3.5-4B-NPU` gave its answer three times.
  "Let me check the file, and I'll fix it" is still nudged. A curly apostrophe
  counts as a straight one: `Qwen3.5-4B-NPU` sometimes writes "I’ll", and one
  such reply, "I’ll use the mail_send_email function…", ended its turn with
  nothing sent (#288).
- **Commands written as text.** Told to make the call, the model often writes
  the command instead (`sed -i ...`, bare or in a ```` ```bash ```` block). A
  reply that is only one such command, or some words and then a
  ```` ```bash ```` block of one command, is run as a `bash` call when it comes
  straight after that nudge or after the result of the last command run this
  way. The usual permission check applies, and the model is told. A command
  given as an answer, with no such nudge before it, is never run. The nudge
  for an empty reply, or for one that was all thinking, counts only once the
  model has made a call in the request: before that, the command may be the
  answer that was asked for ("What command would delete these?"), so it is
  shown, not run (#489).
- **Calls written as JSON.** The model sometimes writes a call as JSON in its
  reply, often in a ```` ```json ```` block:
  `{"tool_name": "edit_file", "arguments": {...}}` (#218). A reply that is
  only such a call, or some words and then the block, is run as that call
  when it names one of the tools under `tool_name`, `name`, `function`,
  `tool` or `tool_call`, and its `arguments` (or `parameters`) hold every
  parameter that tool requires. A parameter the tool does not have, such as
  `"operation": "replace"`, is left out, and the model is told. That is once
  work has begun in the request, or straight after a nudge to make a call (not
  the one for an empty reply or one that was all thinking, as above). The
  usual permission check applies, and the model is told. An edit written
  as JSON that is not such a call, such as `old_text` and `new_text` in a
  list of `changes`, gets "That is text, not a call", naming `edit_file`'s
  parameters, once per request and not on the last step. Neither happens
  when the request, or an earlier one in the conversation, speaks of JSON or
  of tool calls, since it may want one written out as the answer: a
  follow-up such as "Now the same for b.py" need not say it again. A file
  name such as `settings.json` does not count. In 9 `long-file-edit` runs on the NPU, resumed with Qwen3.5's own
  JSON put in, the edit was made in all 9 when the JSON was a call, and in 4
  of 9 after the nudge when it was not. Before, it was made in none.
- **Made-up tool names.** `read_function` or `open_file` runs `read_file` when
  the arguments are a complete call of it. Permissions apply to the real tool.
  gpt-oss asks for its own `open_file` with `line_start` and `line_end`, which
  `read_file` reads as `offset` and `limit` (from `read_file` itself too, and
  so are Qwen3.5's `offset_start` and `offset_end`), and the model is told how
  to ask next time. A namespace before the name is left
  out, so gpt-oss's `container.write_file` runs `write_file`, and
  `repo_browser.open_file` runs `read_file`. Its `container.exec` runs `bash`,
  which reads `cmd` as `command`: `["bash", "-lc", "ls"]` as `ls`. Permissions
  are checked on the command inside. Its `repo_browser.search` runs `grep`,
  which leaves out `max_results`. A name that starts with `file` has its verb
  second: `file_write` runs `write_file`. A name that starts like an
  [MCP server](MCP-Servers#using-them)'s runs none of Hearth's own tools.
- **Other names for parameters.** Every tool reads a model's usual names for
  its parameters as its own: `file_path` as `path`, `old_content` or
  `old_string` as `old_text`, `new_content` or `new_string` as `new_text`,
  `length` as `limit`, `query` as `pattern` and `file_content` as `content`,
  when the tool has the name and not the alias. The
  model is told which names it used. A name that is still unknown gets an
  error that lists the tool's parameters.
- **Wrong paths.** A path that does not exist (a relative path with a leading
  slash, a pieced-together absolute path, a bare file name, a name cut short
  as in `calc.` for `calc.py`) is corrected when exactly one file in the
  project can be meant. The correction is made before you are asked for
  permission, and the model is told. A path into another folder that exists is
  left alone, also when a folder further down is misspelt: a wrong path to a
  note used to change the project's file of that name instead (#354). A folder
  at the root of the disk counts only for a file directly in it, since made-up
  paths such as `/home/user/project/calc.py` begin with one. A name cut short
  in a `bash` command (`sed ... inventory.`) gets the rest of the one file it
  can be. A word inside a quoted message, as in `git commit -m "Update the
  README. Fix typos"`, is left as written, and so is one in a heredoc's text or
  after a `#` that starts a comment.
- **Files in another folder.** `glob`, `grep` and `replace_in_files` used to
  name a file by its path inside the folder searched, wherever that was. In
  the working folder such a path is mostly corrected, as above. Outside it
  nothing corrects it: shown `todo.md` from a folder of notes,
  `Qwen3.5-4B-NPU` opened `todo.md` in the working folder until Hearth stopped
  it (#353). Nor is it corrected when the working folder has a file of that
  name too, or holds more than 20,000 files, as a home folder can, or when the
  lookup skips the folder, as it does `.venv` (#355). A search of the working
  folder or one below it now names each file by its path from the working
  folder, and a search elsewhere by its whole path, so the name opens as it
  is. `glob` also takes a pattern that begins as those names do, such as
  `src/app/*.py` with `src` as the folder.
- **Patterns that lead to another folder.** `glob` found nothing for
  `./src/*.py`, `../*.pdf`, the whole path to `src/*.py` or, on Windows,
  `src\*.py`, and `grep`'s `include` matched no file when it had a `/` in it,
  as `**/*.py` has. The model could then say that there are no such files
  (#388). A `./` at the start is now left out, and on Windows a `\` counts as
  a `/`. When what stands before the first wildcard of `glob`'s pattern is a
  whole path, begins with `~/` or has a `..` in it, it becomes the folder to
  search. You see it as `glob *.pdf in ../docs`, and a wrong one is corrected
  or reported as above. When the model gave a path too, a wrong whole path is
  only corrected to a folder inside that one: `/src/*.py` with `backend` as the
  path does not list the project's own `src`. A pattern that would search the
  whole disk, such as `/**/*.py` or, on Windows, `/mnt/c/**/*.py`, is refused,
  and one that begins with `//` finds nothing: a folder on another computer has
  to be given as the path.
- **True or false as a string.** The model sends `"ignore_case": "False"`,
  which as text used to count as true: `grep` ignored case, and `edit_file`
  with `"replace_all": "false"` replaced every match. A boolean argument given
  as a string is now true only for `true`, `1`, `yes` or `on` (in any case),
  and false for anything else, and the model is told to send true or false.
- **An object as a file's text.** A call made as JSON can hold the contents of
  a `.json` file as an object or a list instead of text, and `write_file`
  wrote it as Python does: `{'debug': True}`. It is now written as JSON, which
  is also what you are asked about. For any other file it is refused, and so
  are `true`, `false`, `null` and a number with a point, since 3.10 arrives as
  3.1 (#387).
- **A field beside the object it belongs in.** Outlook's tools take a whole
  email or event in one `body`. `bonsai-2:27b` gave `subject` and
  `toRecipients` beside the `body`, where the tool lists no such argument, so
  the list of recipients went out as text and Microsoft refused the draft.
  An argument that an MCP server's tool does not take, but that exactly one of
  its object arguments has a field for, is moved into that object and read as
  that field's type, before you are asked about the call. The model is told
  when the call works. One the object has already stays where it is, and so
  does a null, which can stand for no change. Checked with version 0.204.1
  of the Outlook server and a stand-in for Microsoft: the draft's recipients
  went out as a list. With the new times given beside `body`, a change to an
  event went out without them before, and the server said it had worked; now
  they are in it (#251).
- **Long ids copied wrong.** `bonsai-2:27b` added an event to an Outlook.com
  calendar and was asked to move it. It wrote the event's id, 140 characters
  in which a stretch of about 32 stands twice in a row, with that stretch
  three times: 172 characters, refused as malformed. Reading the calendar
  again gave it the right id, and it sent the same wrong one, 8 times in all,
  until Hearth stopped it after 10 steps. So where an MCP server's result has
  an id of more than 100 characters, the model sees a short name such as
  `hearth-id-4f9a2c`, and a call with that name reaches the server with the
  id (see [Long ids](MCP-Servers#long-ids)). A wrong name is refused, never
  put right to the closest one. It also saves the tokens of those ids on
  every step. With a scripted model that copies an id that way, the event moves
  in 2 steps, where it was still not moved after 25 before. With the short
  names `bonsai-2:27b` moved the right event in 10 of 10 runs on a made-up
  mailbox, and then on a real Outlook.com calendar (#251). With whole ids it
  was 8 of 10 (see [Choosing a model](Choosing-a-Model)).
- **Arguments that are almost JSON.** gpt-oss writes a trailing comma
  (`{"path": "notes.txt",}`) or a stray quote after a number
  (`"limit": 50"}`), and asking again for valid JSON costs a step. Outside
  string values, a comma before `}` or `]` is dropped, and so is a `"`
  straight after a number, `true`, `false` or `null` and before `,`, `}` or
  `]`. The call then runs and the model is told what was dropped. Nothing
  inside a string is changed, any other mistake is still sent back as not
  valid JSON, and a call cut off by the token limit is never repaired (#115).
- **Calls cut off by the token limit.** A reply that reaches
  `HEARTH_MAX_TOKENS` in the middle of a tool call can still read as a call,
  with the arguments it got to: a long `write_file` wrote the first part of
  the file over the whole of it and reported success. Such a call is not run.
  The NPU backend ends such a reply with `stop`, not `length`, so a reply
  whose token count reaches the limit counts as cut off whatever it ends
  with (#107). Hearth then asks for that reply once more, with a limit of
  all the room left in the model's window after the prompt, less 256 tokens,
  and shows a note that it did (#125). The prompt's size is the server's
  count; on Lemonade's llama.cpp backend that comes from llama-server's
  timings (#261). Telling the model to send less does
  not help on its own: it writes the whole file again each time. Asked for a
  file of thirty functions with a limit of 600 tokens, Hearth without the
  second ask was cut off 11 to 25 times and wrote no file in 5 runs of 5.
  (Those runs came before the stop after five cut-off calls, below, which
  would now end them after 5 to 7 steps, still with no file.)
  With it, all 5 runs wrote a whole file that Python reads, in 2 or 3
  steps, with no call cut off (two had 28 and 26 functions, the model's
  own miscount). At the default 2,048 tokens, asked for a hundred
  functions, Hearth without it wrote the whole file in none of 3 runs (two
  of them used every step, over an hour each, which the stop would now cut
  to 5 and 15 steps). With it, all 3 runs wrote
  the file in one call, in 13 to 41 minutes. Only one of those files
  parses: the other two each have a line of made-up syntax, a mistake in
  the model's code that asking again cannot fix. The second ask has a
  cost: in 2 runs of 10, the model wrote on far past what was asked (501
  functions for thirty) until the window was full. That one reply took
  about 25 minutes on the NPU and was cut off too. Each time, the model
  then sent less.
  When the window has no room for a longer reply, or the longer reply is
  cut off too, the model is told that its reply was cut off and to send less
  at once. The call stays in the conversation as it was cut, but goes to
  Lemonade with `{}` for its arguments. llama-server reads the arguments of
  every call in the conversation as JSON, and refuses a request at any it
  cannot read. In #175's runs of #308, which keeps a file's older pages,
  the prompt of a long task on `Qwen3.5-9B-GGUF` came within
  `HEARTH_MAX_TOKENS` of the window, and llama-server refused the request
  after a call cut off there: that ended 2 of 3 runs (#312). A call stuck
  repeating itself is not asked for again. When
  `hearth serve` passes a model's reply on to an editor, it leaves the call
  out, so the editor sees a reply that ended at its length limit.
  Ollama does not pass a cut-off call on at all: the reply comes back empty,
  or with only the few words the model said before the call, or the request
  ends with an error. Hearth answers all three as a cut-off call, and first
  asks for the reply once more in the same way: the bigger limit needs only
  the request, not the call. An empty reply whose thinking used up the limit
  is not asked for again. On Ollama the room is at most 16,384 tokens: Ollama
  sends nothing of a call until it is whole, so a longer reply that ran on sent
  nothing until Hearth's 600-second request timeout lost the request. Where
  the model is too slow to write that many in time, by the speed of its last
  reply, the room is what it can write, or the model is told at once to send
  less (#402, see [Running on a GPU](Running-on-a-GPU#on-a-slow-card)). Its
  prompt's size is the larger of Ollama's count and Hearth's own estimate,
  since Ollama may leave out of its count the start of the prompt it kept
  from the request before. The error has no token count, so there the prompt
  is taken to be one and a half times Hearth's estimate, or a closer count of
  the text where that is more (#402). A few words, or a little thinking, count
  as a dropped call, and not as an answer, when the reply's text and thinking
  have fewer than 0.8 bytes for each token Ollama counted for it: a token of
  text is at least one byte, so some of the reply is missing. The words have
  been shown by then, and may come again with the longer reply; the note that
  Hearth is asking again stands between the two. On the GPU the second ask
  after an empty reply took `bonsai-2:27b` from 3 to 6 whole files of 7, and
  after the error it took `ornith-1.5:9b` from 2 to 5, with up to 23 minutes
  for one file where its calls ran on
  (see [Running on a GPU](Running-on-a-GPU)). After three such replies in a
  row with no call, or five cut-off calls in a row, the request ends with a
  note that says so and names `HEARTH_MAX_TOKENS`. The calls need their own
  count: the repeat check misses them, since each one stops at a different
  place, and one that came in Ollama's error has no text to compare (#211). A
  call that is not cut off starts the count again. A longer reply that is cut
  off too counts once.
  Ollama has one more error for a call that stopped in the middle, `XML syntax
  error … unexpected EOF`, which does not name the tool. The model ended that
  call too early itself, so more room would not help: it is not asked for
  again, and the model is told at once to send less (see
  [Running on a GPU](Running-on-a-GPU)).
  An answer in plain text that reaches the limit is not asked for again:
  it is the answer as far as it got. It used to stop in the middle of a
  sentence with nothing to say why. Hearth now adds a note that it stopped
  at the limit of so many tokens, that "continue" gets the rest, and that a
  higher `HEARTH_MAX_TOKENS` allows longer answers (#125).
- **Answers left in the thinking.** With `HEARTH_THINKING` on, the GGUF
  builds of Qwen3.5 sometimes write a whole reply as thinking: 22 of 591
  replies from the 4B and 49 of 533 from the 9B (#263). Hearth does not take
  it for the answer straight away. In 7 of the runs that passed, it was a plan
  or an answer given too early, such as a summary of one of two emails. The
  model is told that its reply was all thinking and asked to go on, at most
  twice per request. If that does not help, or no step is left to ask in, the
  thinking is shown as the answer, with a note that says so. It used to be
  thrown away, and the request ended with "The model gave an empty reply" (#269).
- **Replies stuck in a loop.** A small model sometimes writes one piece
  over and over ("user\n\nuser\n\n...") until the token limit. When a
  streamed reply ends in a piece repeated across 600 characters, it is cut
  there and the model is nudged to go on. Inside a tool call written as
  text, the piece has to repeat across 8,000 characters, about a default
  reply's worth, since a file can repeat a line: a CSV of identical rows
  was cut as a loop and its `write_file` call lost (#87). A call cut in a
  loop is not run, as one cut off by the token limit is not, and the model
  is told to send it without the repeated part. Ollama stops a reply itself
  when one token comes more than 100 times in a row, and ends the request with
  an error. Hearth tells the model the same then, and does not ask for that
  reply again (#125).
- **Repeated calls.** The model often makes a call twice in a row and then
  moves on, so the second call is answered like the first. After a third time
  in a row with the same result it is told to do something else, in a message
  like one from you: a remark in the tool result did not stop it. If the same
  call comes yet again, the request ends with a note instead of using up its
  steps. A path spelled another way (`api.py`, `./api.py`, the full path),
  or `"True"` for `true`, does not make it a different call. Reading a file once more before editing
  it gets no remark. A `glob` or `grep` that runs out of time each time counts
  too, even when it finds a little more, and the model is told to give a
  smaller folder (#465). If the pattern was too slow, it is told to do something
  else, as for other calls (#523).
- **A call that keeps failing.** Asked for a reminder every weekday, on a
  version that had none that repeat, `bonsai-2:27b` used all 25 steps and
  about 737,000 prompt tokens on `remind` calls that were refused. 24 of the
  25 were one call, though from its second time on the result said that this
  exact call had failed and not to repeat it. Now, when the same call has
  failed three times in a request, the model gets a message like one from you that
  names the tool: to read what the error says is wrong, and to make another call
  or say what it tried. If the same call comes yet again, the request ends with a
  note that names the tool and quotes the last error. No model has been run with
  that message yet. "The same call" is told as above, and it has to fail in the
  same way (refused, say, or an error from the tool). The error's words may
  change, since some hold the time left until a reminder.
  Failed calls that differ are not counted, so a model can correct an edit
  step by step. Other calls in between do not start the count again: two
  calls that fail in turn, or a failing edit with a read that works between
  each try, are stopped the same way (#404). So is a failing call that comes with
  others in one reply, whatever its place there (#514). Only the same call
  working, or failing in another way, starts its count again. A
  command that ends with an exit code other than 0 is a result, not a failed
  call: with the same output each time, and nothing in between, it is a
  repeated call. Calls to MCP servers' tools and calls cut off by the token
  limit have counts of their own. A call to a server's tool that was not
  valid JSON never reached the tool, so it counts here. So does one that Hearth
  does not run again, because it [may have run](MCP-Servers#using-them) (#564):
  the message and the note then say to check whether it did (#514). A call that
  Hearth could not read, and of whose arguments nothing came, is not counted,
  since it may not be the same.
- **Searches that find nothing.** Asked about something that is not in the
  project, the model searches for it under one spelling after another
  (`stripe|Stripe`, then `stripe` with `ignore_case`), which the check above
  does not catch. After three searches in a row that find nothing (`grep`,
  `glob`, or a `grep` or `find` in `bash`), whatever their arguments, it gets a
  message like one from you that lists them and says to look for something
  different or say it did not find it. When a search of the request was stopped
  before it had looked everywhere, the message says instead to search the one
  folder that is likely to have it, or to say which folders were searched (#426),
  or to give a simpler pattern if that was too slow (#523).
  After two such messages, a third run of empty searches ends the request with a
  note.
- **Calls to a server that keep failing.** A model can go on guessing at a
  tool of an [MCP server](MCP-Servers) the same way. With a fake Home
  Assistant house connected and asked "what's the temperature upstairs?",
  `ornith-1.5:9b` made one turn-on call a step, each for another name, area
  or kind of device, and used all 25 steps in every run without once reading
  the house's state (GPU runs for #212). After three calls in a row to MCP
  servers' tools that fail, whatever their arguments, it gets a message like
  one from you that lists them and says that guessing again will not work.
  Refused by the server, by the permission mode, or for a missing argument all
  count; a call that works, to any tool, starts the count again. The same call
  over and over has this count too, not the one for a call that keeps failing: a
  busy server may accept it later. One that Hearth does not run again, because it
  may have run, has that other count instead.
  If the server's entry in `mcp.json` lists tools as `read_only`, the message names
  them (three at most) as what to call to see what is there: for Home
  Assistant, `homeassistant__GetLiveContext`. After two such messages, a
  third run of failed calls ends the request with a note. If one of the calls
  [may have run](MCP-Servers#using-them), another message says which, and tells
  the model to check and not to repeat it (#563). No model has been run with that
  one yet. The first message was
  written from the recorded runs. Run on the GPU since, it took
  `ornith-1.5:9b` from 1 pass in 10 runs of the two questions about the
  house to 7: in each of the 7 its next call read the house (#212).
  `bonsai-2:27b` never got the message in its 25 runs: no more than two of
  its calls failed in a row. The message does nothing about a call the
  server accepts: a turn-on that reaches a real lock or garage door is what
  `always_ask` is for (see [Home
  Assistant](Home-Assistant#5-locks-garage-doors-and-alarms)).
- **A call that acts, used to look.** An accepted turn-on answers with the
  devices it matched, and a small model uses that to look. After a turn-on
  was refused, `ornith-1.5:9b` turned on the whole garage to see what was
  there, which opened the garage door (2 of 5 runs), and, asked to dim the
  living room lights, turned them all off to see which there were (#212).
  So once a server refuses a call that acts, Hearth runs the next call that
  acts on it as a look instead: the server's tool that only reads (one its
  entry lists as `read_only`), given the call's area if it has one, or
  nothing if the server refuses that. The call was held back after one with
  guessed arguments was refused, so its arguments are guesses too, and a
  look narrowed by a guess hides what does not fit it. Given the name
  "living", the look showed only Living Room Ceiling, and the model dimmed
  that and left the Floor Lamp; given the domain "sensor", it showed the
  outdoor sensor and not the thermostat upstairs. Every area the model
  guessed was the right room or one the house does not have, and a look at
  one the house does not have is refused. The model gets what the look
  shows, and is told that its own call did not run. On screen the look is
  a step of its own, after the call that did not run (#339).
  Calls that act run again from the model's next reply, the first to see
  the look. One written in the same reply as a look, Hearth's or the
  model's own, does not run either, and the model is told it was written
  before the look. Hearth's look and those calls neither end nor count in
  a run of failed calls, and a server with no `read_only` tool gets none.
  The exact same call as one that [may have run](MCP-Servers#using-them)
  does not run after the look either, and the model is told to check
  whether it did (#564).
  With several `read_only` tools, Hearth looks with one that fits the refused
  call: its name shares a word with the refused tool's, not counting the first
  word (`update-calendar-event` and `get-calendar-view`). Where that does not
  tell them apart, one fits that takes an optional argument the refused tool
  takes too, if not all of them take it. Where nothing does, all of them fit
  if their own names share a word, as Gmail's `search_threads` and `get_thread`
  do. The look must also require nothing beyond the area the call gave. If
  there is no such tool, Hearth makes no look. The model is told that its call
  did not run, and which tool to call first and what it requires: "Call
  outlook_get-calendar-view (it needs startDateTime and endDateTime) or …".
  Where none can be told to fit, it is told of the first three. Before, where
  no tool took the call's area, Hearth looked with the first one listed. With
  the [Outlook.com](Everyday-Tools#outlookcom-mail-and-calendar) entry that is
  `get-calendar-view`, which requires two dates, so the look could not work.
  The list of the mail requires nothing, but shows nothing about an event. No
  model has been run with this part.
  Nor is there a look after a call that was refused for how it was written,
  by Microsoft (`BadRequest` and the like) or by the server's own check of the
  arguments (`Invalid arguments for tool`, as the Outlook server says): what
  is in the mailbox says nothing about that. The next call is run, and counts
  as failed if it fails too.
  Before, `bonsai-2:27b` sent an Outlook draft that could not work, looked at
  the mail, and sent it again until it was interrupted, since each look began
  the count of failed calls again (#251).

  On the GPU, without the look, `ornith-1.5:9b` passed 23 of 25 (five runs
  of each of the five home tasks), with 64 failed calls and 15 messages
  about failing calls. With the look given the call's name and domain as
  well, it passed 24 of 25 in one set of runs and 19 of 25 in another. With
  the look given only the area, it passed 48 of 50 (ten runs of each task),
  with 47 failed calls and no message about failing calls, and opened no
  garage door. In both failures it turned on the garage light after the
  look had shown there is no heater. `bonsai-2:27b` passed 25 of 25 every
  time. Telling the model instead that its call was held back, and to call
  the tool that reads, did not work: `ornith-1.5:9b` wrote that it would,
  and sent the same call again until it was stopped, passing 12 of 25.
- **The wrong Python.** Models type `python` and `python3` as if both
  always existed. Run from PowerShell, `bash` is often WSL's, where only
  `python3` exists; in Git Bash, `python3` can be the Microsoft Store stub.
  In the first benchmark run from PowerShell, the model ran `python report.py`
  until it was stopped for repeating itself. At start-up Hearth asks the shell
  which of the two runs Python 3, and when only one does, the system prompt
  names it. A command that fails with `python: command not found` also gets a
  note saying which one to use.
- **Searches and edits that cannot work.** `glob`, and `grep`'s `include`,
  read `*.{json,toml}` as a choice, as a shell does, where they used to match
  nothing. A `grep` that finds
  nothing says how many files it searched and that it was case-sensitive.
  Files it did not search are not in that count: large ones and PDF and Office
  files are named instead.
  What `glob` finds ends with how many files there are, such as `(4 files)`:
  gpt-oss counted a list of four files as three, every time. `grep` gives no
  such count: with one, gpt-oss got calls and feeds counted right in 6 of 12
  runs, against 12 of 12 without, as it took the count as its answer and
  subtracted from it.
  `edit_file` refuses an edit whose old and new text are the same, where it
  used to report an edit.
- **Edits of a name the model made up.** In a long file of near-identical
  sections, the model edits a line it has not read yet under a name made up
  from the others: `PERISHABLES_RESTOCK_AT` for `PERISHABLE_RESTOCK_AT`
  (#178). Told only that `old_text` was not found, it searched for the
  made-up name again and again. Now, for each line of `old_text` that is not
  in the file, `edit_file` names the file's lines that differ from it by a
  letter or two (at least 0.9 alike), numbered as `read_file` numbers them.
  A line with more than three such lines gets none, since which one was
  meant is not clear. In the 4 recorded `long-file-edit` runs that made up
  the name, the model then made the right edit at once: 6 steps instead of
  9 to 11, and the run that had changed the wrong line passed. Live, it did
  the same in the 3 runs that made up a name. The model also writes a space
  after an underscore, `PERISHABLE_ RESTOCK_ AT` or `PAGE_ SIZE`, even in
  its own reasoning. Then the hint names the right line, but the model
  usually types the space again, as it did with the plain message. So when
  `old_text` matches nowhere, `edit_file` tries it again with each space
  after an underscore inside a name dropped, drops the same spaces in
  `new_text`, and says so in its result: `read PAGE_ SIZE as PAGE_SIZE`
  (#181). Text that has such a space in the file is matched as written. In
  10 `project-page-size` runs a side, alternating with the code before it,
  the 6 runs that wrote the space each made the edit at once and passed,
  mostly in 8 or 9 steps; before, 4 of 7 such runs got through, in 12 to 20
  steps, and one wrote `PAGE_ SIZE = 25` into the file.
  The model also copies `old_text` right and writes the space in `new_text`
  only. That edit matches, and used to put `PAGE_ SIZE = 25` in the file,
  which the model read back and called done (#183). Now a name in `new_text`
  that `old_text` has without the space is read without it, and the result
  says `read PAGE_ SIZE as PAGE_SIZE in new_text`. A name `old_text` lacks,
  or has with the space too, is left as written. In 10 `project-page-size`
  runs a side, it fired in 3, which all passed, and the task went from 7 of
  10 to 10 of 10. Each of the 3 failures was an edit that went through with
  `PAGE_SIZE` not 25, as this one does.
- **Edits with the wrong indentation.** When the first line of an edit
  belongs 4 spaces deep, the model often sends it, and every line after it,
  4 spaces deeper. How `read_file` shows the line makes no difference: with a
  tab after the line number, or `6:`, or `6 |`, it did the same (#59, #73).
  In `fix-root-cause` it sent a line with 8 spaces where the file has 4, in
  every run, and repeated the failing edit until it ran out of steps. When
  `old_text` is not found as written, `edit_file` now also accepts
  whole lines that are all indented by the same amount more or less than the
  file's. It shifts `new_text` by the same amount and says so in its result.
  As with an exact match, a match in more than one place is refused unless
  `replace_all` is set; then each place gets `new_text` at its own depth.
  The model also sent a `def` line at the right depth with its body 4 spaces
  too deep, which is not one shift for every line. So when the lines line up
  depth for depth, they match too: each depth in `old_text` has to stand for
  one depth in the file, and deeper lines have to stay deeper. `new_text` is
  re-indented the same way, and a line of it between two of `old_text`'s
  depths is refused, since which one it belongs to is not clear.
- **Finishing without running the tests.** Asked to fix the cause of a crash,
  the model fixed it where the crash showed, saw the script run, and said it
  was done, while the test of the real cause still failed. A line in the
  system prompt about causes or tests made no difference. When the model
  answers after changing code, and the folder has tests in that language that
  it has not run since, it is now asked once to run them, and to fix the code
  a failing test tests, not the test. Told only to fix what fails, it changed
  the test instead. In two sets of ten runs of `fix-root-cause` a side,
  alternating with the code before it, the default model passed 9 of 20
  instead of 1 of 20. The extra steps have a cost: in the second set, 7 of
  the 10 runs hit the 15-step limit, 2 of the passes among them, so the fix
  is made but the answer is "Stopped after 15 steps". `fix-bug` still passed
  5 of 5 in each set, and `two-failing-tests` passed 0 of 5 against 1 of 5
  without the nudge.
- **Changing the test to pass.** Even told "not the test", the model then
  changed the failing test so it passed: it made the expected value a
  string, or wrapped the result in `float()`. So once a test run after the
  nudge fails, the first edit to a test file its output names is refused,
  with the words "leave it as it is. The code it tests is what is wrong."
  Resumed at that edit in 12 runs, it fixed the code each time. A second
  edit to the same test goes through, for a change that does need the test
  to follow. A test added after the tests passed is not refused, and nothing
  is when the request speaks of tests. Words that let it say the test was
  wrong instead had it do just that.
- **Renames.** Asked to rename a function everywhere, the model made one edit
  after another and did not get through them: it changed the import and not
  the call below it, skipped a file, or cut the old name short and broke the
  line. `replace_in_files` does the whole rename in one call. It replaces
  whole words only, says what it changed and what it left alone (longer words
  that contain the name, hidden folders, files that are not UTF-8), does not
  touch links or binary, PDF and Office files, and asks first like any other
  write. A value is not a name: asked to change one line's `10` to `5`, the
  model sent `10` as the text to replace, and another setting's `10` fifteen
  lines up changed with it. Text with no name in it (a number, a quoted
  number, or a word such as `True` or `null`) is replaced only when it stands
  in one place, not counting the files it leaves alone. In several, nothing
  is changed, and the model is shown each line to pick from with `edit_file`.
  When it was in one place and is also in files that are not UTF-8, those are
  named, but the model is not told to change them.

Less text in the conversation means less to read on every step:

- `grep`, `glob`, `bash`, `web_fetch` and `read_file` return about 6,000
  characters at most. `read_file` cuts between lines and says which line to
  continue from. It used to return 12,000, and after reading that much of a
  long file Qwen3.5 forgot what it had been asked: it described the last
  part it read instead of making the change. In replays it stayed on task
  with up to about 6,800 characters.
- When `grep` searches a folder, no file gets more than a quarter of the
  output, so a data file full of matches cannot hide the source file after it.
- Hidden folders such as `.claude/` and `.github/` are searched after
  everything else, so data kept there does not come before the source files.
- When a call is made again after other work, the earlier copy of a long
  result is removed. A long result is not shown twice in a row either: the
  second time the model is pointed to the first. Results under 500 characters
  are left alone, because a note in place of a result can confuse a small
  model and removing a short one saves nothing.
- On Lemonade, on the NPU and the graphics chip alike, when the pages of one
  file read during a request come to more than 8,000 characters, the older
  pages are replaced by a note giving their line numbers, oldest first. Two
  whole pages of a 646-line file, 12,000 characters, made `Qwen3.5-4B-NPU`
  forget the change it was asked for: it wrote the change out in its answer,
  guessing at lines it had not read, and changed nothing (#58). With the
  first page replaced it searched for the line instead: `long-file-edit`
  passed 9 of 10 runs against 7 of 10 without, alternating, and the runs it
  rescued took 90 to 170 s. The GGUF builds passed it 3 of 3 with the pages
  replaced or kept (#175). Short pages are left alone. Replacing a short
  second page made the model lose its place instead. On Ollama every page
  stays: two whole pages are already more than 8,000 characters, so a model
  never had more than the newest page of a long file, and one that reads a
  file through to answer from it could not ([Running on a
  GPU](Running-on-a-GPU#how-much-conversation-to-send), #203).
- When you send a new request, long tool results from before the previous
  request are dropped; the answers they led to stay.
- History is trimmed at `HEARTH_CONTEXT_BUDGET` tokens (about 40 s of reading
  at the NPU's default of 16,000; on Ollama it is 32,000), not only when the
  model's window is full. Long tool results
  are dropped first, and a result shorter than the note that would replace it
  is never dropped. On the NPU, what came before your latest message is cut
  much sooner: the server reads only the last 4,096 tokens of a prompt with
  `Qwen3.5-4B-NPU`, which leaves about 1,500 for the conversation (see
  [Notes on the NPU](Running-on-the-NPU), #380).
  Elsewhere Hearth counts one token for every 3.5 characters, or, where that
  comes to more, by words, digits and punctuation, much as Qwen's tokenizer does.
  Numbers, logs and hashes take up to 3.5 times what their length says, and used
  to go far over the window with nothing dropped (#497). Chinese, Japanese,
  Korean, Vietnamese and Russian are counted a fifth to a half too high, so less
  of them is sent. For gpt-oss, up to three digits count as one token. Phi-4 and
  other models take them so too, but are sent less of a text full of numbers.
- One long request can fill the budget alone, and most of what it sends is
  in its calls, not their results: `write_file` holds a whole file. Twelve
  files written in one request came to 23,000 tokens with a window of 20,096.
  When a request is still too big for the window after its older results are
  dropped, the long text in its older calls is replaced by a note, oldest first, and the
  path stays. The calls that the two newest results answer are kept whole. A
  call that sends that note as its text is refused, so no file is overwritten
  with it.
- Left to choose, Lemonade sizes the context window to the memory free when
  it loads the model: on the test machine that was 31,535 tokens one day and
  9,007 the next. So at start-up, and on `/model`, Hearth has Lemonade load
  the model with a window of `HEARTH_CONTEXT_BUDGET` + `HEARTH_MAX_TOKENS` +
  the tools' schemas (about 1,600 tokens for Hearth's own) + a margin of 768
  (about 20,400 at the defaults, more with `HEARTH_SEARCH_URL` or MCP servers,
  whose tools add to the schemas). A model already
  loaded with at least that much is left as it is. `hearth serve` loads its
  model in the same way when it starts (#396), but with a larger window where
  you set one in Lemonade. A model that something else
  loads still gets Lemonade's own choice, such as another one that an editor
  asks `hearth serve` for. `hearth --doctor` loads the model the same way,
  reports its window and fails when the window is too small, with the
  Lemonade setting to change: `lemonade config set ctx_size=20416` (or the
  window `hearth --doctor` asks for), then `lemonade unload`.
