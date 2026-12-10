Type a request in plain language. Tool calls show as `● tool summary`, with a
one-line result underneath. A character the terminal would act on instead of
showing, such as an escape sequence in a command's output, a file or a reply,
is written as an escape like `\x1b`, so it cannot clear the screen or set the
window's title.

| Command | What it does |
|---|---|
| `/models` | list downloaded Lemonade models |
| `/model NAME` | switch model (NPU models end in `-NPU`) |
| `/mode ask\|auto\|readonly` | change permissions |
| `/todos` | show the current checklist |
| `/memory` | list what it remembers about you, numbered |
| `/memory edit` | open those facts in your editor |
| `/forget N` | remove fact N, as `/memory` numbers them |
| `/reset` | start a new conversation |
| `/exit` | quit (Ctrl-D also works; Ctrl-C stops a reply) |

**Permissions.** In `ask` mode (the default), reads run freely. That includes a
`bash` command whose programs only read (such as `ls`, `grep`, `find` or
`git log`) and that sends output to no file: `2>/dev/null` and `2>&1` are fine,
`> file` is not. File writes, commands that can change things, web requests
and saving to memory ask first: answer `y`, `n`, or `a` to allow that tool for
the rest of the session. The prompt shows characters a terminal would not, such
as a carriage return, an escape sequence or a newline, as escapes like `\r`,
`\x1b` or `\n`, so a command cannot hide part of itself; a command that has any
also shows each backslash doubled. For `bash`, `a` covers one program (or one subcommand,
such as `git commit`; for a subcommand that is a group, such as `gh pr view`
or `docker compose ps`, the word after it too; for a subcommand that runs a
program, such as `uv run pytest`, that program too). It never covers a command that chains,
pipes, redirects or nests others, one with an option before its subcommand
(`git -C dir status`), a program that only runs another (`sudo`, `bash -c`,
`env`, also as `/usr/bin/sudo` or behind `uv run`), or `run` and `exec` of
`docker`, `podman` and `kubectl`: those are asked about each time. `auto` runs
everything; `readonly` refuses all changes. Commands such as `rm -rf /`,
`mkfs`, `dd` onto a disk or output sent to one (`> /dev/sda`) are always
blocked, with the device quoted or not (a command that only reads, such as
`grep mkfs notes.txt`, or one that writes to `/dev/null`, `/dev/stderr` or a
terminal, is not), but that list is a last-resort safety net, not a sandbox:
use `auto` only in folders you can afford to lose.

**Commands on Windows.** Run natively on Windows, the `bash` tool uses
whichever `bash` comes first on the PATH. When that is Git Bash, commands run
there. When it is WSL's `bash.exe`, they run in WSL through
`wsl.exe --exec bash`, because `bash.exe` expanded `$` variables before bash
saw the command: exit codes were lost, `cd` did not carry over, and the
model's own variables came out empty. Either way, `cd` carries over as a
Windows path, including `\\wsl.localhost\...` after `cd ~` in WSL.

**Long-running and background commands.** A `bash` call returns as soon as
bash itself exits. A background job it starts, such as `npm run dev &`, keeps
running, but what it prints after that is thrown away, and once Hearth has
quit, its next line of output fails, which stops most programs. The tool's
description asks the model to send such a job's output to a file of its own
(`npm run dev > dev.log 2>&1 &`), where it can be read later and the job
outlives Hearth. A command that reaches its timeout (120 seconds unless the
model sets one) is stopped along with everything it started. Password prompts
from `sudo`, `ssh` or `git` work as in a terminal.

**Web pages.** `web_fetch` reads at most the first 2 MB of a response and
stops after 60 seconds, then returns what it has with a line saying where it
stopped. Only about 6,000 characters reach the model anyway, so a large
download no longer fills memory, and a server that keeps sending slowly can
no longer hold the step up for ever.

**Project instructions.** If the working folder has a `HEARTH.md`,
`AGENTS.md` or `CLAUDE.md`, the first one found goes into the system prompt.
Keep it short: it is read again on every step. For the same reason, the
system prompt gives the date without the time, so it stays the same all day;
the model can run `date` when it needs the time.

**Memory.** Facts saved with the `remember` tool live in
`~/.hearth/memory.md`, one to a line, and load in every session. Saving one
asks first in `ask` mode, and so does removing one.

- **Correcting a fact.** Say what has changed ("I've moved from npm to pnpm").
  The model saves the new fact with `remember` and names the old one as the
  fact it `replaces`, which is removed in the same call. For a fact that is
  simply no longer true, it uses `forget`. Both find the old fact by its text,
  whatever the case and spacing. When the text fits several facts, none is
  removed and the model is shown them, to say which it means; when it fits
  none, it is shown the closest. A fact that is already saved is not saved
  again.
- **Doing it yourself.** `/memory` numbers the facts and names the file,
  `/forget 3` removes fact 3, and `/memory edit` opens the file in your
  editor: `$VISUAL` or `$EDITOR` if set, otherwise Notepad on Windows and
  `nano` or `vi` elsewhere. You can also edit or delete the file freely.
  Lines you write by hand need no dash or date, and blank lines stay where
  they are. Keep the file as UTF-8: Hearth will not rewrite one saved in
  another encoding.
- **How much the model sees.** Only the newest 3,000 characters go into the
  system prompt, as whole facts. Once the file is longer than that, the
  oldest facts no longer reach the model: Hearth says so when it starts, and
  `/memory` says which facts they are. Remove what is out of date to make
  room.
