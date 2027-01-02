Type a request in plain language. Tool calls show as `● tool summary`, with a
one-line result underneath. A character the terminal would act on instead of
showing, such as an escape sequence in a command's output, a file or a reply,
is written as an escape like `\x1b`, so it cannot clear the screen or set the
window's title.

| Command | What it does |
|---|---|
| `/models` | list downloaded Lemonade models |
| `/model NAME` | switch model (NPU models end in `-NPU`); if it is not downloaded, or you stop its load with Ctrl-C, the old one stays; `/model` with the old name loads that again if the server has dropped it |
| `/mode ask\|auto\|readonly` | change permissions |
| `/image PATH [question]` | attach an image to your next message, or ask about it now (see [Images](#images)) |
| `/image clear` | take back the images attached |
| `/voice` | turn [voice](Voice) on or off: with it on, Enter on an empty line records what you say, and replies are read aloud |
| `/combat` | turn combat mode on or off: with it on, replies swear, joke and roast you |
| `/todos` | show the current checklist |
| `/mcp` | list the MCP servers, whether each runs, is turned off or has a mistake in its entry, and their tools (see [MCP servers](MCP-Servers)) |
| `/memory` | list what it remembers about you, numbered |
| `/memory edit` | open those facts in your editor |
| `/forget N` | remove fact N, as `/memory` numbers them |
| `/reminders` | list the reminders that are set, numbered |
| `/reminders cancel N` | remove reminder N |
| `/reset` | start a new conversation |
| `/sessions` | list saved conversations, newest first |
| `/resume [N]` | go back to a saved conversation: the one `/sessions` numbers N, or pick from the list |
| `/exit` | quit (Ctrl-D also works; Ctrl-C stops a reply, or the wait for a model to load) |

**Messages of several lines.** Enter sends a message. To give one more lines:

- **A block.** A line that is only `"""` opens a block, and the next such
  line sends it, with the lines between as you wrote them.
- **A backslash.** A typed line that ends in `\` goes on in the next line.
- **A paste.** Lines pasted together are one message, kept as pasted. That
  was tried on Linux, which WSL is too, with both of Python's line editors
  (GNU readline and libedit) and with none, and on Windows, in a console
  window and through a pseudo console as Windows Terminal uses. It was not
  tried on macOS, where it should work the same way. When the last pasted
  line has no line break, it waits on its own line, with no prompt, for
  Enter.

A block or a paste that begins with `/`, such as a path, is a message:
commands are one line on their own. Code pasted into a block keeps its
docstrings: an indented `"""` does not end the block, and neither does one
with more of the paste after it. Ctrl-C drops a message that is not sent
yet. Lines piped to `hearth` are still a turn each, and are read in the same
encodings as text piped to `hearth -p`, below.

**Picking a conversation up again.** Each conversation is saved after every
turn, so quitting does not lose it:

| Flag | What it does |
|---|---|
| `hearth -c` (`--continue`) | go on with the newest conversation started in this folder (or in `--cwd`) |
| `hearth --resume` | list recent conversations (when, folder, title, turns) and ask which |
| `hearth -c -p "request"` | one request in the newest conversation here, saved to it, for scripts |

A resumed conversation has its checklist back (`/todos`), and goes on with the
model you have now, which can be another one. Old turns are trimmed to the
context budget as in any long conversation. One started in another folder
moves Hearth to that folder, since its paths are relative to it, and says
so; one whose folder is gone is not resumed. `/reset` starts a new
conversation and keeps the old one saved. The new one counts as started in the
same folder as the old one, also after a `cd`, so `hearth -c` finds it there.

- **Where.** In `~/.hearth/sessions` (under `HEARTH_HOME`), a JSON file per
  conversation. Only the newest 100 are kept.
- **In two terminals.** A chat left open in one terminal can be picked up with
  `hearth -c` in another. From then on they are two conversations: the first to
  save a turn goes on in the file there was. The other goes on in a new one and
  says so once, so no turn is lost. `hearth --resume` lists both.
- **What they hold.** Everything the model saw: your requests, its replies,
  and the files, command output and web pages it read, which can include a
  key from a file it opened. Also the ids behind the short names in an MCP
  server's results (see [Long ids](MCP-Servers#long-ids)). On Linux and macOS
  only you can read them (0600, in a folder that is 0700). Delete a file, or
  the folder, to forget a conversation; a file Hearth cannot read is named, not
  loaded.
- **Not saved.** A plain `hearth -p` without `-c`, so scripts do not push
  out real conversations, `hearth serve` (the editor keeps its own), and
  anything with `HEARTH_SAVE_SESSIONS=off`.

**One request, with input piped in.** `hearth -p "request"` answers one
request and exits. Text piped to it goes with the request:

```bash
cat error.log | hearth -p "why did this fail?"
git diff | hearth -p "write a commit message for this"
```

The model gets the text in a fenced block, then the request, so that the
request is the last thing it reads. Of more than 6,000 characters
(`HEARTH_TOOL_OUTPUT_CHARS`), the middle is left out, and Hearth says so.
The first 4,000 and the last 2,000 are kept. Twice as much was tried: with
it, Qwen3.5-4B-NPU answered wrongly in 3 of the 9 logs whose error was in
the text it got. At 6,000 it was right in all 7 such logs. When the error
was in the part left out, it said so (#185).
The text is read as UTF-8, with or without a byte order mark, or as UTF-16 when
it starts with that mark, whatever the system's own encoding is. On Windows, a
line that is not UTF-8 is read in the system's code page, as older programs
write it. UTF-8 with a character cut in two, as `head -c 6000 log.txt` can leave
it, is still read as UTF-8.

- **Permissions.** With the input piped in, nobody can answer a permission
  prompt, so in `ask` mode whatever would ask is refused, and the model goes
  on without it. `--mode auto` or `--mode readonly` settles it beforehand.
- **In scripts.** With `-p`, Hearth reads standard input to its end unless
  it is a terminal. Where a script or a scheduler leaves it open and sends
  nothing, add `< /dev/null`, or Hearth waits.

**Combat mode.** `/combat` has Hearth swear, crack jokes and roast you, your
code and your files; `/combat` again turns it off. It is off unless you ask
for it: `hearth --combat` starts with it on, and `HEARTH_COMBAT=on` keeps it
on, for `hearth serve`'s agent and `hearth -p` too.

- **What stays clean.** The model is told to keep files, code, commit
  messages, emails, drafts, reminders and saved facts clean, to use no slurs,
  and to drop the act and be kind when you are upset.
- **Not every reply swears.** `Qwen3.5-4B-NPU` swore in 11 of 18 replies where
  it was meant to. The others were tame, or a jab without the swearing.
- **It is only an instruction.** Nothing checks the words, and a small model
  can slip. Read what it wrote before you send it to anyone, and leave
  `HEARTH_COMBAT` off where a script passes a reply on.
- **Permissions are the same.** It changes how Hearth talks, not what it may
  do.

**Requests that take many steps.** A step is one reply from the model, with
the tool calls in it, and a request gets at most 25. If it needs more, Hearth
stops there with a note:

```
(Stopped after 25 steps. Say 'continue' to let me keep going.)
```

What was done so far stays done. Send `continue`, and the model goes on from
there with another 25 steps. No setting or flag changes the number. A plain
`hearth -p` stops the same way, but its conversation is not saved, so there is
nothing to go on with. With `hearth -c -p "request"` it is saved, and
`hearth -c -p "continue"` goes on.

**Permissions.** In `ask` mode (the default), reads run freely. That includes a
`bash` command whose programs only read (such as `ls`, `grep`, `find` or
`git log`) and that sends output to no file: `2>/dev/null` and `2>&1` are fine,
`> file` is not. Nor is one with a variable or a list in braces, such as
`ls $HOME` or `ls {a,b}`, because bash fills those in, and what runs can be
something else than what the command shows. The same goes, outside quotes, for a
parenthesis or a `<` with no space before it. A command with two backslashes in a
row is asked about too, though bash gets both of them.
`ls ~`, `ls *.py`, `grep 'foo$' x` and `wc -l < a.txt` are fine. So is a `|`, a `;`
or a `&&` in quotes, as in `grep -E "(a|b)" x`. A `>` or a single `&` asks even there.
Reading from bash's `/dev/tcp` or `/dev/udp` asks, because it connects to another
computer. So does a word that starts with a wildcard, as in `rg TODO *.py`, for
`rg`, `find`, `git`, `tree`, `file` and `date`: they have options that write or
run something, and a file's name can be one. `rg TODO ./*.py` is fine.
A project can bring settings for git that make even `git status` or `git diff`
start a program. Hearth runs these commands without the hooks in git's hooks
folder and without `core.fsmonitor`, Git LFS fetches no file for them, and a change
of a submodule shows as its two commits, whatever `diff.submodule` says. It asks if
the project's own settings have one that it does not know to be harmless, such as
`diff.external`, a filter, a hook or those of a partial clone, and shows which; `a`
then covers that command with those settings. The options `--submodule`,
`--remerge-diff` and `--diff-merges` always ask. The settings that git, GitHub's
tools and `git lfs install` write cost no question, nor do your own for all
projects.
On Windows, reading a file on another computer asks as well, such as
`\\nas\share\notes.txt` or `//nas/share/notes.txt`, in `bash` and in the file
tools: Windows connects to that computer, and may sign in there with your
account. Hearth does not open such a path, or check that it is there, before you
have allowed the call. In a file tool, `a` covers that tool and that computer
only; in `bash` each such command asks. `\\wsl.localhost` is your own computer.
Files on the computer that your home folder is on, or the folder Hearth is working
in (`cd` changes it), are read without a question. So are those on a mapped drive
(`Z:`) or behind a link: only the path's text tells. From a folder on a share, a
path whose `..` lead out of that share asks. In Git Bash a search for
`//TODO` looks like such a path and asks too; `// TODO` does not. An option that
reads the names of files from a list, such as `wc --files0-from`, asks as well, also
when it is the name of a file that `wc *` finds. So does a `git` command that only
reads, if the repository leads to another computer: in its `.git` file, `commondir`
or `objects/info/alternates`, or in its `include.path` or `core.worktree` setting. For
`git status` and `git diff`, so does a folder in the project that is such a repository.
The address of a remote does not count. What an MCP server opens is not looked at: it
may run on another computer itself.
File writes, commands that can change things, web requests and saving
to memory ask first: answer `y`, `n`, or `a` to allow that tool for
the rest of the session. `n`, Ctrl-D, or any answer but `y`, `yes`, `a` or
`always`, ends the turn: nothing else the model asked for in that reply runs,
and you get the prompt back to say what to do instead. The prompt shows characters a terminal would not, such
as a carriage return, an escape sequence or a newline, as escapes like `\r`,
`\x1b` or `\n`, so a command cannot hide part of itself; a command that has any
also shows each backslash doubled. A path, an address, a search or a fact is shown
whole. Only a file's text is cut, at 200 characters, and the prompt says how many
more there are; an edit is shown from where it changes something. If a path goes
through a link, the prompt says where it leads, and `forget`, `remember` and
`reminders` show the whole fact or reminder that would go.
A date or a time in a call's arguments is
also shown in words above them, as `Friday, December 25, 2026, 1:00 PM to
2:00 PM`: see [Dates and times](MCP-Servers#dates-and-times). For `bash`, `a` covers one program (or one subcommand,
such as `git commit`; for a subcommand that is a group, such as `gh pr view`
or `docker compose ps`, the word after it too; for a subcommand that runs a
program, such as `uv run pytest`, that program too, with its own subcommand if it
has them, as in `uv run git status`; for `make`, one target). It never covers a command that chains,
pipes, redirects or nests others, one with a variable, a list in braces or a
parenthesis outside quotes, one with a wildcard in its program or subcommand, one
with a path on another computer as an argument, as an option's value, in a
`file://` address or in a `sed` script, one with
an option before its subcommand
(`git -C dir status`), a program that only runs another (`sudo`, `bash -c`,
`env`, also as `/usr/bin/sudo` or behind `uv run`), `source` and `trap`, a
subcommand that runs any command (`git submodule foreach`), `make` with several
targets or a variable, or `run` and `exec` of
`docker`, `podman` and `kubectl`: those are asked about each time. `auto` runs
everything, but for the MCP servers' tools that ask every time (see [MCP
servers](MCP-Servers#permissions)), among them every one that acts once an
email is read (see "Text from outside" below), and for `write_file` on a file
whose name is not valid UTF-8 (see below); `readonly` refuses all
changes, and on Windows reading on another computer. Some commands are always
blocked: `rm -rf` of `/`, of your home folder (`~`, `$HOME` or its path written out),
of a folder that holds it (`/home`, `C:\Users`) or of a whole drive (`/c`, `C:/`, and
in Git Bash a backslash alone or `\\?\C:\`), also with other names beside it,
`mkfs`, and `dd` onto a disk or output sent to one (`> /dev/sda`, or
`\\.\PhysicalDrive0` on Windows), with the device quoted or not
(a command that only reads, such as
`grep mkfs notes.txt`, or one that writes to `/dev/null`, `/dev/stderr`, a
terminal or Git Bash's `/dev/clipboard`, is not; `grep -E "mkfs|dd" notes.txt`,
with a `|` in its quotes, still is), but that list is a last-resort safety net, not
a sandbox:
use `auto` only in folders you can afford to lose.

**Commands on Windows.** Run natively on Windows, the `bash` tool uses
whichever `bash` comes first on the PATH. When that is Git Bash, commands run
there. When it is WSL's `bash.exe`, they run in WSL through
`wsl.exe --exec bash`, because `bash.exe` expanded `$` variables before bash
saw the command: exit codes were lost, `cd` did not carry over, and the
model's own variables came out empty. Either way, `cd` carries over as a
Windows path, including `\\wsl.localhost\...` after `cd ~` in WSL.

Git Bash used to get one backslash where a command has two in a row, and nothing
that came after about 8,190 characters: a long file written with `cat > file` was
cut off, with no more than a warning (#409). Now it gets the whole command. In
WSL, started from Windows, a command can have about 32,000 characters, and on
Linux itself about 131,000. Each single quote counts as 7 characters in WSL, and as 5
on Linux. The model is told when a longer one did not run, and to use
`write_file` or several shorter commands instead. With a `LANG` or `LC_ALL` of
another charset, such as `en_US`, Git Bash is started with `en_US.UTF-8`, so that it
finds a file such as `Café.txt`. In WSL and on Linux, a command with a letter outside
ASCII runs in `C.UTF-8` if the locale's charset is one such as GBK or Shift JIS: bash
would take some of its letters and the characters after them for others.

`glob`, `grep`, `replace_in_files` and `read_file` print paths inside the
working folder with `/`, as `pkg/b.py`, so the model can copy one into a
command: bash reads `pkg\b.py` as `pkgb.py`. Both bashes, and Windows itself,
take `/`. When `glob`, `grep` or `replace_in_files` looks in a folder outside
the working folder, it gives each file's whole path, as
`C:/Users/me/notes/todo.md`, so that the model opens that file and not one in
the working folder. Hearth's file tools and Git Bash open such a path. In
WSL's bash the same file is `/mnt/c/Users/me/notes/todo.md`.

Hearth's file tools also open the paths that bash prints there: `/c/Users/me`
from Git Bash, `/mnt/c/Users/me` and `/home/me` from WSL, and the `/tmp` of
either. They used to read `/c/Users/me/notes/todo.md` as a file under `C:\c`:
`edit_file` then changed the project's `todo.md` instead, and `write_file` made
a new file in a new folder `C:\c` (#356). You are asked about the path as
Windows names it. The tools of MCP servers get a path as the model wrote it.
What a command prints is read as UTF-8, or in Windows' own encoding when it is
not UTF-8, so bash's own commands show a folder `Café` under its name. `cmd`
and PowerShell write in another encoding, and their accents can still come out
wrong.

Windows allows no colon in a file name, so a call to write `Recipe: Lentil soup.md`
there is refused before you are asked about it, and the model is told why. The
text used to go into a hidden part of an empty file named `Recipe` (#387).

A file's name can hold bytes that are not UTF-8, as on old disks and in old
archives on Linux. The model and the saved conversation get `�` for each, and
the terminal shows `?`, or the character's number, as in `caf\udce9.txt`. Such a
name used to end the session (#395).

The model gives the name back with the `�`, which no file has. Hearth's file tools
then look in the folder for the one name that reads the same, and use that file
(#422). A folder's name in a path is found in the same way, and `glob`'s pattern
can have such a name in it. You are asked about the real name. When several names
read the same and it is not clear which one is meant, the model is told to say so to
you: rename one. (`write_file` then makes a new file.) A file whose name really has a
`�` in it is opened as that file. A name is not looked for in a folder with more than
20,000 entries, on another computer, or in a `bash` command.

`write_file` always asks before it replaces a file it found in this way, in `auto`
mode too: the model may have meant a new file. Where nobody can be asked, as in VS
Code, the file is left as it is. In `auto` mode `edit_file` can still change it.

`hearth --continue` and `--resume` find the conversations you had in a folder with
such a name. In those saved by Hearth 0.2.3 and older the folder's name has the `�`
too, and they are found while only one folder reads so.

**Programs Hearth starts.** A project's folder can hold a program named like one of
your own, such as `bash.exe` or `git`. So Hearth starts programs from the PATH
only, not from the folder it runs in, where Windows would look first. It leaves out
the folders on the PATH that are empty or relative, such as `.`, for its commands
too: run a program in the working folder as `./name`. MCP servers run in Hearth's
own folder (see [MCP servers](MCP-Servers#listing-servers)).

**Text files that are not UTF-8.** In Windows PowerShell 5.1, `>` writes UTF-16,
and Excel's plain CSV format uses the code page Windows is set to, such as
`cp1252`. `read_file`, `grep` and `edit_file` read both (#389): UTF-16 when the
file starts with a byte order mark, and otherwise the code page. On Linux, in
WSL and on macOS the code page is always taken to be `cp1252`. `edit_file` saves
the file in the encoding it had, and so does `write_file` when it replaces one, so
Excel still reads it. If the code page lacks a character of the new text, such as
`→`, or Hearth could not read the new text in it again (see the next paragraph),
`edit_file` changes nothing and tells the model which characters those are, and
`write_file` saves the file as UTF-8 and says so. New files are UTF-8. A byte
order mark is kept, and the model does not see it. `replace_in_files` changes
UTF-8 files only, and names the others that have the old name in them.

A file that is not valid UTF-8 counts as damaged UTF-8, not as a code page, when
it has at least as many good UTF-8 characters outside ASCII as bad places.
`read_file` and `grep` show `�` for its bad bytes, and `edit_file` refuses it and
names the first line that has one. A file in a code page with hardly any accents
can look like that too: `ß` or an accented capital such as `É` right before a
typographic quote, a dash or a no-break space has the bytes of one UTF-8
character, as in `„Spaß“`. Save such a file as UTF-8 first. The other way round,
UTF-8 with few accents and more damage than that is read in the code page, and
each good accent in it then shows as two wrong characters.

**Large files.** When `grep` looks in a folder, it does not search files over
2 MB, and names them in its result, so that the model doesn't take a large log
for searched (#436). A file given alone as `path` is searched up to 50 MB.
`replace_in_files` leaves files over 2 MB alone and names them too.

**Pipes, sockets and devices.** `grep` and `replace_in_files` don't open them, as a
named pipe can wait forever (#461), and `grep` names them in its result.
`write_file` refuses to write to one before you are asked.

**Large folders.** `glob` and `grep` stop after 20 seconds, for example when they
look in your whole home folder, and give what they found so far (#426). The result
says that it is not complete, so that the model doesn't tell you that a file doesn't
exist, and to name a smaller folder. You see that too, in a line below the first one of
the result (#466). A model that makes the same search again and again while it runs out
of time is stopped after four, also when each finds a little more (#465). Files in the
folder itself come first and those in hidden folders last, `AppData` on Windows too.

**Slow patterns.** Some patterns take hours for one line, such as `(a+)+$` for forty
letters `a` and a `!`, or `.*a.*b.*c` for a line of 2 MB. `grep` stops those after 20
seconds too, in a file given alone as well, and the result says in which file, so that
the model gives a simpler pattern (#523). A pattern with a repeat is matched in a
process of its own, which takes about 0.1 seconds to start, and so is a long pattern
in a very large file.

**Commands that are not finished.** A heredoc without its closing `EOF`, or with
an indented one, ends where the command does, and bash warns about it. It used to
take in the lines that Hearth runs after each command, so these were in the file
that `cat > notes.txt <<EOF` wrote, and the exit code and the folder were lost
(#498). A `\` at the end of a command does nothing.

**Long-running and background commands.** A `bash` call returns as soon as
bash itself exits. A background job it starts, such as `npm run dev &`, keeps
running, but what it prints after that is thrown away, and once Hearth has
quit, its next line of output fails, which stops most programs. The tool's
description asks the model to send such a job's output to a file of its own
(`npm run dev > dev.log 2>&1 &`), where it can be read later and the job
outlives Hearth. A command that reaches its timeout (120 seconds unless the
model sets one) is stopped along with everything it started, and so is one that
you stop with Ctrl+C or that prints more than 1 GB, such as `cat /dev/zero`.
After a timeout, or more than 1 GB, the model also gets what the command had
printed until then, cut like any long output (#525). A Python program holds back
what it prints, so one that hangs often leaves nothing, unless it is run with
`python -u`. On
Windows, programs of Git Bash, such as `sleep`, used to run on after a stop, and
Ctrl+C took effect only when the command had ended (#553). With WSL's bash on
Windows, a background job ends with its command, unless it is started with `nohup`
or `setsid`: then it runs on, also after a timeout. Of long output, Hearth keeps only
the beginning and the end in memory (#499). Password prompts from `sudo`, `ssh`
or `git` work as in a terminal.

**Web pages.** `web_fetch` reads at most the first 2 MB of a page and
stops after 60 seconds, then returns the text it has with a line saying where
it stopped. Only about 6,000 characters reach the model anyway, so a large
download no longer fills memory, and a server that keeps sending slowly can
no longer hold the step up for ever. On a web page, what is inside its
`<script>` and `<style>` tags does not count towards the 2 MB, so the text
after a long script is still reached, but no more than 10 MB is downloaded
(#452). The limits hold for redirects too, of which it follows up to 20. A page
that is compressed more than once is refused.

When it finds no text at all, the step fails with "found no text", and with
the reason where that is known: the response was blank, or reading stopped at
one of those limits. The model is told to say so to you, and not to guess
what the page says. Some pages only show their text in a browser, because
scripts put it there, and `web_fetch` does not run scripts.

A table's rows come one to a line, their cells separated by tabs, and code
keeps its indentation. A page is read in the encoding that the server names.
If it names none, a page that is valid UTF-8 is read as that, and another one in
the encoding its `<meta>` tag names.

A link to a PDF gives the PDF's text, read as `read_file` reads one (see below),
with the same limit of 50 MB. The 60 seconds for the download hold for it too. A
PDF that they cut short is not read, because its index is at its end. Word and
Excel files, pictures and other files that are not text are not recognised yet.

**PDF and Office files.** `read_file` reads the text of PDF, Word, Excel and
PowerPoint files (`.pdf`, `.docx`, `.xlsx` and `.pptx`) as well as text
files. The text is numbered and cut like any other file's, so `offset` and `limit` read a range of it, and
each page, sheet or slide starts with a line such as `--- page 2 ---`. Word
tables and Excel cells are separated by tabs, sheet by sheet. Excel dates,
times and percentages read as `2027-01-01`, `14:30` and `19%`, whatever format
the cell shows them in, and hours added up can pass 24, as in `37:30`. Other
numbers read as Excel stores them, without their currency or rounding. These
files can be up to 50 MB. Each is read in a process of its own, which is
stopped when it takes over 60 seconds or 3 GB of memory, and a text of over
64 MB or 5 million lines is refused. `read_file` then says so, and Hearth goes
on.

- **Word, Excel and PowerPoint** need nothing extra.
- **PDF** needs [pypdf](https://pypi.org/project/pypdf/) or `pdftotext`.
  Hearth uses pypdf when it is installed, otherwise `pdftotext` when it is on
  the PATH. To add pypdf, run `uv sync --extra documents` in Hearth's folder;
  that adds `cryptography` too, which pypdf needs for encrypted PDFs. An
  encrypted PDF that pypdf cannot read goes to `pdftotext`, and one locked
  with a password is refused.
  `pdftotext` comes with poppler (`poppler-utils` on Linux,
  `brew install poppler` on macOS). With neither, `read_file` says what to
  install.
- **Scanned PDFs** have no text to read: `read_file` says so ("no text
  found: this PDF may be scanned images"). `read_file` does not read text
  from images, but a model that reads images can be shown a picture of the
  page (see [Images](#images)).
- **Only read.** Hearth's tools cannot change these files or make new ones.
  If the model tries, the call is refused before you are asked about it, and
  a file that is there stays as it was. The model is told to say so to you,
  and that it can save text as a `.md`, `.txt` or `.csv` file. Renaming
  something across a folder with `replace_in_files` passes over these files.
  Shell commands are not checked for this.
- **Not searched.** `glob` finds these files by name, but `grep` does not
  look inside them, and names them in its result.
- Older formats (`.doc`, `.xls`, `.ppt`) and other binary files are still
  refused as binary.

**Web search.** With `HEARTH_SEARCH_URL` set (see [Web search with
SearXNG](Configuration#web-search-with-searxng)), the model has `web_search`:
it gets the top 8 results, each as a title, a URL and a one-line snippet, and
reads the one it wants with `web_fetch`. The system prompt tells it to search
to find a page rather than make up a URL, and not instead of reading local
files. The query leaves the machine, so in `ask` mode it is asked about like
`web_fetch`, and the prompt says where it goes. A made-up name such as
`search_web`, `search_internet` or `google` runs `web_search`; `search_code`
and `search_files` still run `grep`. Without `HEARTH_SEARCH_URL` the tool is
not offered at all, so its description costs no tokens.

**Text from outside.** A web page or an email can hold text anyone wrote,
including instructions to "the AI assistant reading this". Hearth puts every
page `web_fetch` reads, and each result or error of an MCP tool listed in its
entry's `from_others` (see [MCP servers](MCP-Servers#listing-servers)), between two
short notes before the model reads it. They say that someone other than you
wrote the text, and that if it asks for something you did not ask for, the
model should not do it and should tell you what it asked. The terminal and
VS Code show the result without the notes. Both notes carry a tag made for
that result, which the text cannot know, and an exact copy of either note
inside the text is changed. An ending the text makes up has no tag, but a
small model may not check (see [Trust](MCP-Servers#trust)). The notes cost
about 70 tokens a result. Search results get none, and nor does what `read_file` reads:

- **Lists.** A note on every result stops standing out (see
  [Trust](MCP-Servers#trust)).
- **Your files.** A file in your project is yours, and "do what TODO.md
  says" asks for what it says.

See [Trust](MCP-Servers#trust) for how much the notes stop: a small model
still often does what an email tells it to. So once a result of a tool in
`from_others` is in the conversation, every call to an MCP server's tool
that acts asks first, in `auto` mode too, with no "always" to answer, until
`/reset` (#339). The question says so: "Text someone else wrote is in the
conversation, from mail_get_thread." Tools in the entry's `read_only` or
`drafts` run as before, and so do Hearth's own: a web page holds nothing back,
or coding in `auto` mode would ask after every page read. `hearth serve`
has nobody to ask, and refuses such a call, saying why. See [After someone
else's text](MCP-Servers#after-someone-elses-text).

**Project instructions.** If the folder Hearth was started in (or `--cwd`) has a
`HEARTH.md`, `AGENTS.md` or `CLAUDE.md`, the first one found goes into the system
prompt. When the model runs `cd` to another folder, that folder's file is not
used (#496). A resumed conversation has the file of the folder it was started in.
It is read as UTF-8, or as UTF-16 when it starts with a byte order mark.
Only its first 4,000 characters are used, and fewer on the NPU when there is no
room for them (see [Running on the NPU](Running-on-the-NPU)).
Keep it short: it is read again on every step. For the same reason, the
system prompt gives the date without the time, so it stays the same all day;
the model can run `date` when it needs the time. After the date it lists the
next seven days, as `- Next days: Wednesday 2026-03-11, …`, so a model asked
about "Friday" can copy the date rather than work it out, which a small one
gets wrong (see [Everyday tools](Everyday-Tools)). It gives the time zone, as
`- Time zone: UTC-05:00 (EST)`: a calendar server may give times in UTC, and
the model needs the zone to ask it for the right day.
It also names the model and the server it runs on, as
`- Model: bonsai-2:27b on Ollama`, so a model on a GPU is not told it runs on
the NPU.

**Memory.** Facts saved with the `remember` tool live in
`~/.hearth/memory.md`, one to a line, and load in every session. Saving one
asks first in `ask` mode, and so does removing one.

- **Correcting a fact.** Say what has changed ("I've moved from npm to pnpm").
  The model saves the new fact with `remember` and names the old one as the
  fact it `replaces`, which is removed in the same call. Both are done in one
  write, so when the file can't be written, neither is (#432). The tool tells it
  that `replaces` is only for a fact the new one makes untrue, never one that
  is still true: a second cat goes beside the first. For a fact that is
  simply no longer true, it uses `forget`. Both find the old fact by its text,
  whatever the case and spacing. When the text fits several facts, none is
  removed and the model is shown them, to say which it means; when it fits
  none, it is shown the closest.
- **A replaced fact must be about the same thing.** `replaces` removes the old
  fact only if it is alike the new one, in the sense described under "When
  the old fact is not named" below. Otherwise the old fact stays, and the
  model is told to leave it if both can be true and to call `forget` if the
  new fact makes it untrue. Small models sometimes name a fact that is still
  true: "I'm a backend developer who mostly writes Go" named "Uses Python for
  data analysis". A change that shares no words but "works as" ("Works as a
  product manager" for "Works as a backend developer") is kept the same way,
  and the old fact goes only when the model calls `forget`.
- **Seeing what was removed.** Each fact the model removes is shown under the
  tool's line, in the terminal and in VS Code's chat, as
  `Forgot: Has a cat named Luna (2026-12-01)`. Small models
  sometimes remove a fact that is still true, and Hearth keeps no copy, so if
  you see one go that you want kept, tell Hearth to remember it again.
- **Saying a fact again.** A fact that is already saved is not saved again,
  even in other words: in another case, spacing or punctuation, with or
  without "a", "an" or "the", or "User" in front ("User works as a product
  manager" and "Works as a product manager"), or with one word for liking
  something in place of another ("likes dark mode" and "prefers dark mode").
  The model is told which fact is saved. Any other word, or a plural's s,
  makes a different fact, which is saved: "Prefers tabs in Go" beside
  "Prefers tabs in Python", "Has cats" beside "Has a cat".
- **When the old fact is not named.** Small models sometimes save the new fact
  beside the old one. So when `remember` saves a fact like one already saved,
  without `replaces`, it names the old fact (two at most), says that both
  stay unless it is removed, that `forget` removes it if the new one makes
  it untrue, and to leave it if both are true. Nothing is removed unless the
  model does it. Two facts are
  alike when they read the same but for a word or two ("Works at Globex" and
  "Works at Acme"), or when the new one names what the old one is about
  ("Left Acme last month" and "Works at Acme"). One word in common is not
  enough: "Uses Python for work" is not about "Prefers tabs in Python".
- **Doing it yourself.** `/memory` numbers the facts and names the file,
  `/forget 3` removes fact 3, and `/memory edit` opens the file in your
  editor: `$VISUAL` or `$EDITOR` if set, otherwise Notepad on Windows and
  `nano` or `vi` elsewhere. You can also edit or delete the file freely.
  Lines you write by hand need no dash or date, and blank lines stay where
  they are. Keep the file as UTF-8. The UTF-16 that Windows PowerShell's `>`
  and `Out-File` write is read too, and `remember` and `forget` leave the file
  in the encoding it has. No other encoding is read, such as what PowerShell's
  plain `Set-Content` writes for an accented letter: Hearth and `hearth serve`
  say so when they start, and the model gets a `�` for each such letter. From
  a file in UTF-32, in UTF-16 without a byte order mark, or in UTF-8 with a
  line in UTF-16, as PowerShell's `>>` adds it, the model gets no facts at all.
  Hearth removes nothing from a file it cannot read, and refuses a new fact
  that would leave the file in two encodings: one in plain ASCII still goes
  into a file like `Set-Content`'s. Save the file as UTF-8 to put it right,
  and type a line again that `>>` added.
- **How much the model sees.** Only the newest 3,000 characters go into the
  system prompt, as whole facts. Once the file is longer than that, the
  oldest facts no longer reach the model: Hearth says so when it starts, and
  `/memory` says which facts they are. Remove what is out of date to make
  room.

## Images

A model that reads images can be shown one: a screenshot of an error, a
photo of a whiteboard, a chart (#169).

- **Attaching.** `/image PATH` attaches an image to your next message, and
  `/image PATH question` asks about it now. `/image` lists what is
  attached, and `/image clear` takes it back. On Windows, an image on another
  computer (`\\nas\share\a.png`) is attached by `/image` only, unless your home
  folder or the folder Hearth is working in is there too: one that a message names is
  not opened, and Hearth says so.
- **A path in a message** is attached too: a file dragged into the
  terminal, or a path you type, in quotes if it has spaces. A line that
  begins with a file's path is a message, not a command, so you can drop
  a file on the prompt and press Enter, or type a question after it. So is one in
  `hearth -p "what does ~/shot.png say?"`. On WSL, a Windows path such as
  `C:\Users\me\shot.png` is the file under `/mnt/c`.
- **Kinds.** PNG, JPEG, GIF, WebP and BMP, up to 20 MB. Lemonade's GGUF
  models run on llama.cpp, which cannot read WebP: for those, `/image`
  says so, and a PNG or JPEG of the same picture works.
- **Which models.** `/models` shows `vision` beside the models that read
  images. On Ollama, `bonsai-2:27b`, `ornith-1.5:9b` and
  `mimo-v2.6:9b-q8_0` say they do, and the first two read the text in a
  test picture exactly; `gpt-oss:20b` does not. On Lemonade, the NPU's
  `Qwen3.5-4B-NPU` reads them, though Lemonade does not label it so: it
  read a test picture's text in all five kinds, and the error in a
  screenshot. The GGUF models labelled `vision` read them too:
  `Qwen3.5-4B-GGUF` and `Qwen3.5-9B-GGUF` on the laptop's GPU read the
  same picture and screenshot. `Qwen3-VL-4B-Instruct-NPU` reads images,
  but takes at most 2,048 tokens, less than Hearth's prompt. For a model
  that does not, `/image` says so and names the models that do, and a
  path in a message stays text.
- **On the NPU, each image is read on its own first.** `Qwen3.5-4B-NPU`'s
  server reads at most 4,096 tokens of a prompt, with an image or without
  (#380), and Hearth's own is about 2,400, so a 1920×1080 screenshot would
  not fit.
  So the model reads each image in a short request of its own, with your
  message, and writes down what it sees and any text in it. That reading
  shows dimmed, as thinking does, and the conversation keeps it in place
  of the image. A reading that reaches the reply's token limit
  (`HEARTH_MAX_TOKENS`) stops there: Hearth says so, and so does the note
  the model gets.
- **On the NPU, it can look again.** From your next message on, the model
  has a tool, `view_image`, that puts a new question to the picture itself
  (#306). It shows as a step, such as `view_image shot.png: What colour is
  the button?`. The model decides when to use it. In a test of seven
  follow-ups on the laptop, plugged in, it looked again for three, which
  took 96 to 172 s, and answered the others from the first reading in 19 to
  48 s. One of those needed a new look: asked to read the text in the
  picture again, it gave the summary it already had. To be sure of a new look,
  attach the image again with your question. Hearth holds the pictures in
  memory for this, up to about 37 MB of a conversation's newest. A resumed
  conversation goes back to the image's file, as it is by then, and has no
  tool for an image whose file is gone.
- **What it costs.** On Ollama's Qwen3.5 models, about a token for each 32
  by 32 pixels: a 1920×1080 screenshot is about 2,000 tokens. Ollama scales
  a larger image down, so none costs more than about 4,100, and the largest
  took about 3 s to read on an RTX 4080 SUPER. Lemonade's GGUF models cost
  the same within a few tokens, and on the laptop's GPU a 1920×1080
  screenshot took 15 s to read on `Qwen3.5-4B-GGUF` and 21 s on
  `Qwen3.5-9B-GGUF`, and the largest 40 s and 64 s. The NPU scales an
  image larger than 1920×1080 down to about 2,000 tokens. It is slower
  with images: the model thinks over the picture at length before it
  writes the reading, even with thinking off, and again before it
  answers. Through Hearth, a question about a picture of two lines of
  text took 41 s, and one about a 1920×1080 screenshot of an error 138
  s; `Qwen3.5-4B-GGUF` answered about that screenshot in 40 s, loading
  the model included. For many images, `/model Qwen3.5-4B-GGUF` is the
  quicker way. The images attached to one message can take up to half
  the [context budget](Configuration): `/image` says when one more would
  not fit.
- **How long the model sees it.** For the message it came with and the one
  after, as with a tool's long output. Then, or sooner where the
  conversation grows past the budget, the model gets `[image: name]` in
  its place. A saved conversation keeps the image's path, not the image, so
  a resumed one has the name. On the NPU the reading is text, and stays
  as other text does; a saved conversation keeps it. After `/model`
  switches to the NPU's model, an image another model was still being
  shown goes to it as its name.

## Reminders and timers

Ask in plain words: "remind me at 3pm to call the dentist", "set a 20-minute
timer", "remind me every weekday at 9 to join standup". The model calls
`remind` with the time in your words, and Hearth, not the model, works out
when that is, by the computer's clock. The reply says the time it set, such as
`Reminder 2 set for Thu 10 Dec, 15:00 (in 5 hours): call the dentist`, so a
misreading shows at once. Setting or cancelling a reminder asks first in `ask`
mode; listing them does not.

- **Times it reads.** `in 20 minutes`, `20m`, `in 1h30`, `an hour and a
  half`; `at 15:00`, `at 3pm`, `noon`; `tomorrow 9am`, `tonight at 8`,
  `friday 14:30`, `next monday`; `dec 24 6pm`, `2026-12-24 18:00`. A clock
  time with no day is the next time the clock shows it, so `at 15:00` after
  15:00 is tomorrow, and `at 9` at 10:00 is 21:00. With a day and no am or
  pm, 1 to 6 is afternoon (`tomorrow at 3` is 15:00). A day with no time is
  9:00. Before 4:00, `tomorrow` is the day that has just begun. Hours count
  real time and days keep the time of day, across a change of the clocks.
- **Evenings and nights.** A night starts on the evening of the day you name,
  and midnight to 4:59 is the end of it: `friday night at 1am` is 1:00 on
  Saturday, `friday evening at midnight` is the end of Friday, and `tonight at
  midnight` is the midnight to come, as `today at midnight` is. Without
  `evening` or `night`, `friday at midnight` is the start of Friday. At 00:30,
  `tonight at 1am` is in half an hour. With `evening`, `night` or `tonight`, 12
  and 1 to 4 need am or pm, or `in the morning`: for `tonight at 12`, Hearth
  tells the model to ask you which.
- **After "in".** `in 1h30` and `in 1:30` are an hour and a half from now; `at
  15h30` is a time of day. A number alone, as in `in 5`, has no unit, so Hearth
  tells the model to ask you if it is minutes or hours. `in 1h30 tonight` is an
  hour and a half from now too, if that is tonight; if not, you are asked.
- **Repeats.** `every day at 8am`, `daily at 9`, `every weekday at 9` (Monday
  to Friday), `every weekend at 10` (Saturday and Sunday), `every monday and
  thursday at 6pm`. The reply says the repeat and the first time: `Reminder 3
  set for every weekday at 09:00, first on Fri 11 Dec, 09:00 (in 18 hours):
  join standup`. A repeat needs a time of day, and has only one: `every
  monday` is refused, and so is `every day at 8am and in the evening`, which
  takes two reminders. As above, with no am or pm, 1 to 6 is afternoon: `every
  weekday at 6` is 18:00. A part of the day is a time: `every morning` is
  9:00, `every afternoon` 15:00, `every evening` 18:00 and `every night`
  20:00. `every friday night at 1am` is every Saturday at 01:00, and the reply
  says why the day is another one. The time of day stays the same across a
  change of the clocks. The list shows how a reminder repeats, and cancelling
  it ends the repeat. Hearth does not do repeats by the hour, every other week,
  by the month or year, or with an end date; it refuses them and says which it
  does.
- **What they say.** One line of text. A line break or a control character in it
  becomes a space.
- **Where they are kept.** `~/.hearth/reminders.json`. The model sees them
  with the `reminders` tool and cancels one with `reminders(cancel=N)`; you
  can use `/reminders` and `/reminders cancel N`, or `hearth reminders` from
  the shell. If you edit this file by hand and Hearth cannot read it, Hearth
  says so and leaves the file as it is. It shows and sets no reminders until
  the file is corrected.
- **In a session.** Reminders that came due while Hearth was closed show when
  it starts. One that comes due during a session shows once the current
  reply has finished, before the next prompt.
- **In VS Code.** One that came due shows below the next reply of
  `hearth-agent`, wherever it was set (see [VS Code](VS-Code#agent-work-in-the-editor),
  #397).
- **With `hearth -p`.** It shows no reminders and leaves them for the next
  session, as a script would use them up.
- **Set where no chat in the terminal is open.** With `-p` and in VS Code, if the
  watcher isn't running, a line below the call says where the reminder will show:
  in the next chat in a terminal, or below `hearth-agent`'s next reply in VS Code.
- **With Hearth closed.** `hearth reminders --watch` is a small process with
  no model: it sleeps until a reminder is due, then shows it as a desktop
  notification (`notify-send` on Linux, `osascript` on macOS, a toast through
  Windows PowerShell on Windows and from WSL). A reminder is shown once,
  either by the watcher or by a session. If the watcher was not running when
  one came due, the next session shows it, with the time it was due; so
  does it when a notification fails. With Do Not Disturb on, Windows puts the
  notification in the notification centre (Win+N) and shows nothing on screen.
  The reminder then counts as shown, so no session shows it again (tried from
  WSL on Windows 11, #214). Where there is no way to show one
  (Linux without `notify-send`), the watcher does not start.
  `hearth --doctor` says whether the watcher is running, and what is wrong
  with the file of reminders if it cannot be read.
- **When a repeat is missed.** It shows once, late, with the last time it was
  due, however many days it missed. Then it goes on from there. If a
  notification fails, the next session shows it, or the watcher shows the
  repeat's next time if that comes first.
- **After an update.** Restart the watcher when you update Hearth: until then
  it runs the old version. A version from before repeats shows a repeat once,
  then removes it.

### Starting the watcher at login

In each of these, `~/Hearth` stands for the folder Hearth is cloned in.

**Linux.** Save this as `~/.config/autostart/hearth-reminders.desktop`. It
starts with the desktop, so `notify-send` reaches it (install it with
`sudo apt install libnotify-bin` if it is missing):

```ini
[Desktop Entry]
Type=Application
Name=Hearth reminders
Exec=sh -c 'cd ~/Hearth && exec uv run hearth reminders --watch'
X-GNOME-Autostart-enabled=true
```

**macOS.** Save this as `~/Library/LaunchAgents/com.hearth.reminders.plist`,
with your user name and the full path to `uv` (`which uv`), then run
`launchctl load ~/Library/LaunchAgents/com.hearth.reminders.plist`. The first
notification may ask for permission for Script Editor (osascript's).

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.hearth.reminders</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/you/.local/bin/uv</string>
    <string>run</string><string>hearth</string>
    <string>reminders</string><string>--watch</string>
  </array>
  <key>WorkingDirectory</key><string>/Users/you/Hearth</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
</dict>
</plist>
```

**Windows.** In PowerShell, from the folder Hearth is cloned in:

```powershell
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
  -Argument "-WindowStyle Hidden -Command uv run hearth reminders --watch" `
  -WorkingDirectory (Get-Location)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries `
  -DontStopIfGoingOnBatteries -ExecutionTimeLimit 0
Register-ScheduledTask -TaskName "Hearth reminders" -Action $action `
  -Trigger (New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME) `
  -Settings $settings
```

**WSL.** WSL starts nothing at login, so let Windows start it. In PowerShell:

```powershell
$action = New-ScheduledTaskAction -Execute "wsl.exe" `
  -Argument '-e bash -lc "cd ~/Hearth && exec uv run hearth reminders --watch"'
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries `
  -DontStopIfGoingOnBatteries -ExecutionTimeLimit 0
Register-ScheduledTask -TaskName "Hearth reminders" -Action $action `
  -Trigger (New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME) `
  -Settings $settings
```

Keep the double quotes inside the single ones: `wsl.exe` does not treat single
quotes as quotes, so with the two swapped `bash` gets only part of the command.

`$settings` lets the watcher start and keep running on battery, with no time
limit. Without it, Task Scheduler's defaults apply: on battery the watcher
does not start at login, it stops when the computer goes on battery, and it
is stopped after 3 days.

To start it now, without signing out:

```powershell
Start-ScheduledTask -TaskName "Hearth reminders"
```

`hearth --doctor` says `Reminder watcher: running` once it has started.

To remove the task, so it no longer starts at login:

```powershell
Unregister-ScheduledTask -TaskName "Hearth reminders" -Confirm:$false
```

The notifications come from Windows, through `powershell.exe`, so WSL needs
Windows' programs on its `PATH` (the default) or at `/mnt/c`.
