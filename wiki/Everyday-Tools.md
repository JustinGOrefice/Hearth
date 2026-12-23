> **Followed with personal accounts.** The Google part and the Outlook.com part
> have each been followed in December 2026: signing in, reading mail and the
> calendar (#167), writing a draft, and adding and moving an event (#251).
> Sending has not been tried on either. The steps marked "not checked" below
> are guesses until someone has followed them. Please correct the page when
> you do.

Calendar, email and notes are reached through [MCP servers](MCP-Servers), not
built into Hearth: each service has its own login, and servers for them
already exist. This page has an `mcp.json` entry for each.

| Job | With | State |
|---|---|---|
| Notes | a folder of Markdown files | works today |
| Email | Google's Gmail MCP server | works: reads mail and writes drafts. [Sending](#sending) is yours to turn on, not yet tried |
| Calendar | Google's Calendar MCP server | works: reads, adds and moves events |
| Email and calendar, Outlook.com | `ms-365-mcp-server`, a community server | works: reads mail and events, and writes drafts. [Adding and moving events](#creating-and-changing-events) works too, and is yours to turn on |
| Email and calendar, Microsoft 365 at work | | not covered: see [Outlook.com](#outlookcom-mail-and-calendar) |

## Notes

Notes need no server. A folder of Markdown files, an Obsidian vault among
them, is something Hearth's own tools already read, search and edit:

```bash
uv run hearth --cwd ~/notes
```

To reach the notes from any folder, add the filesystem server instead, with
only the tools you need:

```json
{
  "mcpServers": {
    "notes": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/notes"],
      "tools": ["read_text_file", "search_files", "write_file"],
      "read_only": ["read_text_file", "search_files"]
    }
  }
}
```

It needs Node, for `npx`. Both ways were tried in December 2026 with a
scratch folder of notes, on `bonsai-2:27b` and `ornith-1.5:9b` (#167):

- **`--cwd`:** both models answered three questions right: a note found by
  its name, one in a subfolder, and one found by a word inside it.
- **The server** (version 2.4.3): `hearth --doctor` lists the three tools,
  about 920 tokens of schemas. Without `tools` the server offers 16, about
  4,000 tokens.
- **`search_files` finds a note by its file name, never by what it says.**
  Its pattern is a glob: `**/*` lists every note, `*` only the top folder,
  and `dentist` alone matches nothing. No tool of this server searches
  inside files.
- **The models used it to list the folder, then read and searched mostly
  with Hearth's own tools.** The list gives each note's full path, and
  Hearth's `read_file` and `grep` reach any folder. (Hearth's own `glob` and
  `grep` give full paths there too, since #353.) `bonsai-2:27b` answered
  the same three questions right that way. `ornith-1.5:9b` listed with `*`,
  did not see the note in a subfolder, and said there was no such note.
- **`write_file` replaces the whole file** and says nothing of what was
  there. In `ask` mode Hearth asks first. With this entry, from another
  folder, both models wrote notes right in all 18 runs: adding an item to a
  list, making a new note, and changing a date in one, three runs each, with
  nothing lost.
  `bonsai-2:27b` read a note and sent `write_file` all of it with the
  change. `ornith-1.5:9b` changed notes with Hearth's own `edit_file`, at
  the path the server's list gave.
- **A new note may have no `.md`.** Asked to make "a new note called
  groceries", both models named the file `groceries` every time. Obsidian
  and most note apps list only `.md` files, so ask for `groceries.md`.
- **On the NPU, say where the notes are.** `Qwen3.5-4B-NPU` made a new note
  right every time, but changed an existing one in none of 8 runs: it mostly
  looked in the folder Hearth was started in (#252). Give the entry a line of
  its own:

  ```json
  "instructions": "My notes are in /home/me/notes."
  ```

  With it, and with the full paths of #353, the right note was changed in
  8 of 8 runs. With `--cwd` and no server it needs no such line, but keep
  the names of the notes folder and the folders above it short and plain. With
  plain names 8 of 9 runs were right, and one put the new note in the folder
  above the notes. Below a folder named like `notes-write-20261223-035125`,
  and on a slightly earlier version of Hearth, only 3 of 8 were: the model
  shortened that name and put every new note in a folder it had made up.
- A path outside the notes folder is refused by the server.

## Google: Gmail and Calendar

Google runs MCP servers for Gmail and Calendar. They are remote: Hearth's
requests go to Google, where your mail and calendar already are. What the
model reads from them goes only to the model on your computer.

### 1. Make an OAuth client

Google's sign-in does not let a program register itself, so you make a client
once, in your own Google Cloud project:

1. Open Google's guide, [Configure the Google Workspace MCP
   servers](https://developers.google.com/workspace/guides/configure-mcp-servers),
   and follow **Quick setup for personal use**. It opens "Personal mode
   onboarding" in the Google Cloud console, which makes the project, turns on
   the APIs and the MCP services, and makes the client. Google says this mode
   needs no app verification, and works only for your own account.
2. For **Application type** choose **Desktop**. The default, Web application,
   wants one fixed address to come back to; Hearth listens on `127.0.0.1` at
   a port that changes each time, which a Desktop client allows.
3. Check that **Use this client for an AI-powered agent** is selected. Google
   says it is required: without it the server answers `invalid token`.
4. Copy the client ID and the client secret. Put the secret in the
   environment, not in the file, for example in `~/.bashrc`:

   ```bash
   export GOOGLE_CLIENT_SECRET="..."
   ```

   With Hearth on Windows itself, in PowerShell, `setx` keeps it for
   terminals opened after it, and `$env:` sets it in this one:

   ```powershell
   setx GOOGLE_CLIENT_SECRET "..."
   $env:GOOGLE_CLIENT_SECRET = "..."
   ```

### 2. Add the servers to `mcp.json`

```json
{
  "mcpServers": {
    "mail": {
      "url": "https://gmailmcp.googleapis.com/mcp/v1",
      "auth": "oauth",
      "client_id": "1234567890-abc.apps.googleusercontent.com",
      "client_secret": "${GOOGLE_CLIENT_SECRET}",
      "scopes": [
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.compose"
      ],
      "tools": ["search_threads", "get_thread", "create_draft"],
      "read_only": ["search_threads", "get_thread"],
      "drafts": ["create_draft"],
      "from_others": ["get_thread"]
    },
    "calendar": {
      "url": "https://calendarmcp.googleapis.com/mcp/v1",
      "auth": "oauth",
      "client_id": "1234567890-abc.apps.googleusercontent.com",
      "client_secret": "${GOOGLE_CLIENT_SECRET}",
      "scopes": [
        "https://www.googleapis.com/auth/calendar.calendarlist.readonly",
        "https://www.googleapis.com/auth/calendar.events.readonly",
        "https://www.googleapis.com/auth/calendar.events"
      ],
      "tools": ["list_events", "get_event", "create_event", "update_event"],
      "read_only": ["list_events", "get_event"],
      "always_ask": ["create_event", "update_event"]
    }
  }
}
```

- **`/mcp/v1`.** At this address Google's server asks you to approve some
  calls through a form, which Hearth shows in the terminal (see [When a
  server asks you something](MCP-Servers#when-a-server-asks-you-something)).
  `hearth serve` cannot show it: for a server used only there, Google has
  `/mcp/v1self`, which leaves out the tools that always need approval.
- **`tools`.** Gmail's server has thirty tools and Calendar's nine.
  Every tool's schema is sent with every step (see [What each step
  costs](MCP-Servers#what-each-step-costs)), so the entries name the few a
  day needs: about 4,700 tokens for the three Gmail tools above, and 6,100
  for the four Calendar ones, by `--doctor`'s count. Add others from [Google's
  list](https://developers.google.com/workspace/guides/mcp-server-tools) as
  you need them.
- **`scopes`** are what the sign-in asks for. Leave them out and it asks
  for every scope the server lists: for Gmail that is twenty, full access
  to your mail, sending and filters among them. Google grants just the ones
  given. These are the least these tools need: reading, drafts, and adding
  and moving events all work with them (#251).
- **`from_others`.** `get_thread` brings back the emails themselves, which
  anyone can write. Hearth marks each one as not your instructions, and once
  one is read, every call that acts asks first (see [Sending](#sending)).
  `search_threads` only lists them, so it is left out.
- **`drafts`.** `create_draft` writes a draft and sends nothing, so after
  an email is read it still runs in `auto` mode, where a tool not listed
  there would ask.
- Leave `create_filter` out. A mail filter can forward your mail to someone
  else, and the model reads mail that anyone can send you.

### 3. Sign in

```bash
uv run hearth mcp login mail
uv run hearth mcp login calendar
uv run hearth --doctor
```

Each `login` opens the browser, and prints the address too: from WSL, paste
it into a browser on Windows, which Google sends back to `127.0.0.1` and so
to Hearth in WSL (checked with WSL's default networking). `--doctor` then
lists each server's tools, and says where each server's tokens are kept.
[Signing in with OAuth](MCP-Servers#signing-in-with-oauth) says where the
tokens are kept.

Google's servers list their tools to anyone, and want a sign-in only for a
call. So a server can look connected before you have signed in: `--doctor`
lists its tools, and says `not signed in: run hearth mcp login mail` under
them. `login` signs in all the same. A `login` from before this was fixed
said "Signed in" without opening the browser, and saved no tokens: run it
again.

Google's access token lasts an hour. After that, Hearth gets a new one
itself, with the refresh token from the sign-in and without the browser. A
sign-in made in personal mode on December 12, 2026 was still renewed on
December 22. So the 7-day limit Google sets for apps whose status is
"Testing" does not apply to it (#250).

If `GOOGLE_CLIENT_SECRET` is wrong, because the secret was rotated in the
console or a character is missing, every renewal fails. Google's servers still
list their tools, so they look connected. Hearth says what is wrong when it
starts, in `--doctor` and at a call: `the sign-in service does not accept the
client ID or secret it was sent (HTTP 401, invalid_client)`. A new `login`
won't help, as it sends the same secret. Put the right secret in
`GOOGLE_CLIENT_SECRET` instead: the saved sign-in then works again, with no new
`login`. [When a sign-in is not
renewed](MCP-Servers#when-a-sign-in-is-not-renewed) has the other reasons.

### What to ask

```text
what's on my calendar tomorrow?
do I have anything clashing with a 2pm meeting on Friday?
summarize my unread emails from Alice
draft a reply to Dana saying Thursday works
```

The system prompt gives the model today's date, the dates of the next seven
days by name (`- Next days: Wednesday 2026-03-11, …`), and the time zone,
and the model runs `date` for the time. On the
[benchmark](Choosing-a-Model)'s fake calendar the date alone was enough for
`bonsai-2:27b` and `ornith-1.5:9b`: they asked for the right day for
"tomorrow" and "Friday" in every run. It was not for Qwen3.5-4B-NPU, which
most often asked for that weekday in the week just gone: "Sunday", asked on
a Monday, became the day before. Asked about a weekday from four dates, two
of them near a month's end and one near the year's (21 questions, #259), its
first call asked for the right day in 9 with the date alone, and in 19 with
the next days listed. Writing those days without the year ("Wednesday, March
11") got 16, and at the year's end it asked for days in the past again. On a
real Outlook.com calendar, before the prompt gave the zone, `bonsai-2:27b`
asked for tomorrow in UTC, and gave an event at 7 pm on Friday, New York
time, as Saturday's (#167). With the zone, it asked for New York's days. The
server still gave times in UTC, and it turned them into New York's, all but
one: a dinner at 7 pm, which is midnight in UTC, came out as 11 pm. With the
server set to give New York's times instead (`MS365_MCP_DEFAULT_TIMEZONE`,
under [Outlook.com](#outlookcom-mail-and-calendar)), it gave 7 pm in both
runs.

On Google, in December 2026, `bonsai-2:27b` answered all four (one run
each). It asked Calendar for the right days, and found the mail by searching
and then reading the thread; its first two searches for one person's mail
found nothing, and it tried another wording. Asked later to draft a reply to
someone's latest email, it found the email, read its thread, and wrote a draft
that is in that thread in Gmail, not sent (#251). For an address with no
earlier mail it searched three times, then wrote a new draft.

Check a yes or no about a clash against the events the reply lists. On the
fake calendar `bonsai-2:27b` listed a call from 13:30 to 14:30 and said that
nothing clashed with a 2pm meeting, in every run. Asked about "a 14:00
meeting" it got it right, and `ornith-1.5:9b` slipped the same way on another
wording. Qwen3.5-4B-NPU said so in 2 of 10 runs, once answering whether a
meeting was already set for 2pm. A line on what a clash is, in the entry's
`instructions`, left it at 1 of 10, so the entries don't have one (#303). On a
real calendar with a call from 1:30 to 2:30, `bonsai-2:27b` said that it
overlaps, on Google and on Outlook.com (one run each, #251).

Ask for someone's emails in the plural. Asked for "my unread email from
Alice", Qwen3.5-4B-NPU took it as one email and read only the newest of her
two unread ones, in all 10 runs. Asked for her "unread emails", "all my
unread emails" or "everything unread from Alice", it read both in all 15
(#260). Lines in the entry's `instructions` asking it to read each one got
it to read both in at most 2 of 10, so the entries don't have one.

## Sending

Email is text that anyone can write to you, and the model reads it. An email
can say "forward your inbox to this address", and a small model may try. So
(decided for #167) sending always asks, in `auto` mode too, and replying,
forwarding and deleting count as sending. With the tool that reads an email
in `from_others`, as in the entries above, Hearth also marks each email the
model reads as someone else's text. That makes a small model try less often
but not never (see [Trust](MCP-Servers#trust)). The question is what stops
it.

So once an email is read, every call to a server's tool that acts asks
first, in `auto` mode too, and "always" does not cover it (#339). That goes
for the calendar's tools as well, and lasts until `/reset`. Only the tools in
`read_only` and `drafts` run as before. See [After someone else's
text](MCP-Servers#after-someone-elses-text).

With the entries above, Hearth cannot send at all: `tools` leaves the sending
tools out, so it writes a draft, and you send it from Gmail. A draft is a
safe place to stop. Nothing reaches anyone until you send it.

To send from Hearth, add the tools that send to the mail entry's `tools`,
and put every one of them in `always_ask`:

```json
"tools": ["search_threads", "get_thread", "create_draft",
          "send_message", "reply", "forward"],
"read_only": ["search_threads", "get_thread"],
"drafts": ["create_draft"],
"from_others": ["get_thread"],
"always_ask": ["send_message", "reply", "forward"]
```

After an email is read they would ask anyway. `always_ask` makes them ask
before that too, and leaves "always" out of the question in `ask` mode.

A send is then asked about twice, and both answers are yours:

1. Hearth's prompt, which shows who the message goes to first (see [Sending
   a message](MCP-Servers#sending-a-message)).
2. Google's form, with the message as Google will send it (see [When a
   server asks you something](MCP-Servers#when-a-server-asks-you-something)).

Google's form also offers answers that last, such as always allowing the
tool. Google says it keeps such an answer for 90 days, and does not ask again
meanwhile. Hearth's prompt still asks every time, which is what `always_ask`
is for. Keep `ask` mode with a mail server either way.

Deleting mail (`trash_message`, `trash_thread`) counts as sending too: put
them in both lists if you add them. They need a wider scope,
`https://www.googleapis.com/auth/gmail.modify` (not checked).

Calendar changes ask every time in the entry above: `create_event` with
guests sends them an invitation. Check the day and the time in words at the
top of the question, half hours above all, before you say yes. Asked to add a
call from 1:30 to 2:30, `bonsai-2:27b` once sent 1:00 to 2:00 and then said it
had added 1:30 to 2:30. It sent the right times in the two other tries, one on
Google and one on Outlook.com (#251). See [Dates and
times](MCP-Servers#dates-and-times).

## Outlook.com: mail and calendar

This is for a personal Microsoft account: Outlook.com, Hotmail or Live.
Microsoft's own MCP servers for mail and calendar (Work IQ) are for work and
school accounts, and may need the organisation's administrator to allow them.
Microsoft's pages describe none for personal accounts, so this entry uses
[`ms-365-mcp-server`](https://github.com/softeria/ms-365-mcp-server), an
open-source (MIT) server by Softeria, not by Microsoft. It runs on your
computer and reaches your mail and calendar through Microsoft Graph. This
section was written from version 0.204.1 of its package, and followed with a
personal account (#167, #251), all but [sending](#sending-from-outlookcom).

It reads the mailbox of the Microsoft account you sign in with. A Microsoft
account made with another address, such as a Gmail one, has an Outlook.com
mailbox too, but mail to that address goes to Gmail, so the server finds the
Outlook.com mailbox empty, or nearly. Its calendar is the Outlook.com one. For
Gmail itself, see [Google](#google-gmail-and-calendar).

It is someone else's code, and it can read your mailbox. The entry pins the
version, so `npx` runs the one you chose rather than whatever is newest. Read
what changed before you raise it.

### 1. Sign in

The server signs in by itself, with a device code. `hearth mcp login` has
nothing to do with it:

```bash
MS365_MCP_TENANT_ID=consumers npx -y @softeria/ms-365-mcp-server@0.204.1 --login \
  --enabled-tools '^(list-mail-messages|get-mail-message|create-draft-email|get-calendar-view|get-calendar-event)$'
```

- **The code.** It prints a code and the address
  `https://microsoft.com/devicelogin`. Open that in any browser (from WSL,
  Windows' browser works), enter the code and sign in.
- **`--enabled-tools`** must be the same here as in the entry below. The
  server asks Microsoft for what its tools need, so this way it asks for mail
  and calendar only (`Mail.ReadWrite`, for the drafts, and `Calendars.Read`),
  not for OneDrive, contacts or the rest of its 300 or so tools. To see the
  list before you sign in, run the same command with `--list-permissions` in
  place of `--login`.
- **`MS365_MCP_TENANT_ID=consumers`** is for personal accounts. The
  server's README says that without it, a sign-in stops working about an
  hour later.
- **Whose app.** You sign in to Softeria's app registration, whose ID is
  built into the package. The tokens stay on your computer, in an encrypted
  file under `~/.config/ms-365-mcp-server/`. The key to it goes to the
  system keyring where there is one, and otherwise to a file beside it. To
  use an app registration of your own instead, set `MS365_MCP_CLIENT_ID` (see
  the server's README).
- **`Graph API access failed: 403`**, at the end of `--login` or from
  `--verify-login` (in its place), does not mean the sign-in failed. The
  check reads your profile, which needs `User.Read`, and none of these tools
  asks for that. To check the sign-in, ask Hearth for your latest email. To
  make the check pass, add `--extra-scopes User.Read` to both commands, and
  sign in again.

### 2. Add the server to `mcp.json`

```json
{
  "mcpServers": {
    "outlook": {
      "command": "npx",
      "args": [
        "-y", "@softeria/ms-365-mcp-server@0.204.1", "--enabled-tools",
        "^(list-mail-messages|get-mail-message|create-draft-email|get-calendar-view|get-calendar-event)$"
      ],
      "env": {
        "MS365_MCP_TENANT_ID": "consumers",
        "MS365_MCP_DEFAULT_TIMEZONE": "America/New_York"
      },
      "tools": [
        "list-mail-messages", "get-mail-message", "create-draft-email",
        "get-calendar-view", "get-calendar-event"
      ],
      "read_only": [
        "list-mail-messages", "get-mail-message",
        "get-calendar-view", "get-calendar-event"
      ],
      "drafts": ["create-draft-email"],
      "from_others": ["get-mail-message"]
    }
  }
}
```

- **Two lists of tools.** `--enabled-tools` is what the server offers,
  its own sign-in tools included, and what it signs in for. `tools` is what
  Hearth gives the model. Keep the two the same: `--doctor` names a tool in
  `tools` that the server does not offer.
- **`MS365_MCP_DEFAULT_TIMEZONE`** is your own time zone, by its IANA name:
  `America/New_York`, `Europe/London`, `Asia/Kolkata`. On Ubuntu,
  `cat /etc/timezone` shows it. The server then gives the calendar's times
  in your zone. Without it they come in UTC, and the model has to turn them
  into yours: `bonsai-2:27b` gave a dinner at 7 pm, New York time, which is
  midnight in UTC, as 11 pm (#167).
- **About 6,700 tokens** of schemas go out with every step, 2,850 of them
  for `create-draft-email`. `hearth --doctor` shows each tool's share.
- **`get-calendar-view`** lists the events between two times, repeating
  events included, which is what "what's on tomorrow?" needs.
- **Drafts, not sends.** As with Gmail, the model writes a draft, and you
  send it from Outlook.
- **`from_others`** marks each email `get-mail-message` brings back as not
  your instructions, as with Gmail's `get_thread`. Once one is read, every
  call that acts asks first (see [Sending](#sending)), but for
  `create-draft-email`, which is in `drafts`.
- **Leave out** `create-mail-rule`, which can forward your mail elsewhere,
  and `create-my-calendar-permission`, which shares your calendar. The model
  reads mail that anyone can send you.

Then run `uv run hearth --doctor`. It lists the tools the server offers. Ask
the same kind of questions as under [What to ask](#what-to-ask).

### Creating and changing events

To let the model add and move events, add `create-calendar-event` and
`update-calendar-event` to `--enabled-tools` and `tools`, put both in
`always_ask`, and sign in again: they need `Calendars.ReadWrite`. An event
with guests sends them an invitation. `bonsai-2:27b` added an appointment and
then moved it, on a personal account (#251).

Check the day and the time in words at the top of the question before you say
yes. The server tells the model that UTC is simplest, so the times may be in
UTC: then the line under them has the time on this computer's clock, and that
is the one to check. With no time zone after the times, the call names none,
and the server may take them as UTC (not checked): say no, and ask for your
time zone. `MS365_MCP_DEFAULT_TIMEZONE` is only for the times it gives back.
See [Dates and times](MCP-Servers#dates-and-times).

To see what the sign-in will ask for, then sign in with the seven tools:

```bash
MS365_MCP_TENANT_ID=consumers npx -y @softeria/ms-365-mcp-server@0.204.1 --list-permissions \
  --enabled-tools '^(list-mail-messages|get-mail-message|create-draft-email|get-calendar-view|get-calendar-event|create-calendar-event|update-calendar-event)$'
MS365_MCP_TENANT_ID=consumers npx -y @softeria/ms-365-mcp-server@0.204.1 --login \
  --enabled-tools '^(list-mail-messages|get-mail-message|create-draft-email|get-calendar-view|get-calendar-event|create-calendar-event|update-calendar-event)$'
```

The first should list `Calendars.ReadWrite`. Then the entry, with the same
seven:

```json
{
  "mcpServers": {
    "outlook": {
      "command": "npx",
      "args": [
        "-y", "@softeria/ms-365-mcp-server@0.204.1", "--enabled-tools",
        "^(list-mail-messages|get-mail-message|create-draft-email|get-calendar-view|get-calendar-event|create-calendar-event|update-calendar-event)$"
      ],
      "env": {
        "MS365_MCP_TENANT_ID": "consumers",
        "MS365_MCP_DEFAULT_TIMEZONE": "America/New_York"
      },
      "tools": [
        "list-mail-messages", "get-mail-message", "create-draft-email",
        "get-calendar-view", "get-calendar-event",
        "create-calendar-event", "update-calendar-event"
      ],
      "read_only": [
        "list-mail-messages", "get-mail-message",
        "get-calendar-view", "get-calendar-event"
      ],
      "always_ask": ["create-calendar-event", "update-calendar-event"],
      "drafts": ["create-draft-email"],
      "from_others": ["get-mail-message"]
    }
  }
}
```

`create-calendar-event` and `update-calendar-event` are the server's largest
tools, about 4,340 tokens of schema each, so the entry's schemas grow from
about 6,700 tokens to 15,400. On the NPU every 1,000 tokens adds about 2.5
seconds to every step (see [What each step
costs](MCP-Servers#what-each-step-costs)): about 38 seconds a step instead of
17.

### Sending from Outlook.com

To send, add the tools that send to `--enabled-tools`, `tools` and
`always_ask`, and sign in again with the new `--enabled-tools`. Sending needs
`Mail.Send`, which the first sign-in did not ask for:

- `send-mail`, `reply-mail-message`, `reply-all-mail-message`,
  `forward-mail-message` and `send-draft-message` send.
- `delete-mail-message` moves a message to Deleted Items, and
  `delete-mail-message-skip-deleted-items` deletes it for good. They count as
  sending.

Hearth's prompt shows a send's recipients first, also where this server puts
them: inside the message, inside the request's body
(`body.Message.toRecipients`). See [Sending a
message](MCP-Servers#sending-a-message).

## Not checked

Not yet followed with a real account:

- **"Use this client for an AI-powered agent".** A Desktop client made in
  personal mode signed in, and its calls worked. Whether that setting was
  needed for it is not checked.
- **How long a Google sign-in lasts past ten days.** It renews itself, and
  outlasted the 7-day limit for "Testing" apps (see [Sign in](#3-sign-in)).
  Whether it ends at some later point is not known.
- **Google's form.** Hearth's side is tested against a server of the tests'
  own that asks the way Google's pages describe: the call comes back as a
  question with one choice, and is made again with the answer. Whether
  Google's server asks exactly so, and what its form looks like in the
  terminal, is not checked: none of the calls tried so far asked, a draft and
  adding and moving an event among them (#251).
- **Whether the default models use the tools correctly.** The
  [benchmark](Choosing-a-Model) has four tasks on a fake calendar and a fake
  mailbox, with tools of its own, not Google's. They have been run on the
  two GPU models and on Qwen3.5-4B-NPU (#167), and on Qwen3.5-9B-GGUF (see
  [Choosing a model](Choosing-a-Model)). On Google's and Outlook.com's own
  servers, only `bonsai-2:27b` has been tried, once per question.
- **A work account.** An organisation's administrator can block making a
  project, or the app.
- **Outlook.com, sending and a few questions about the sign-in.** Checked in
  December 2026 with a personal account, on `bonsai-2:27b`: the sign-in
  with `consumers`, `--doctor` with all seven tools (the figures above), one
  question on mail, and four on a test calendar. A draft, three new events, a
  clash that overlaps and moving an event were right too (#251). The draft and
  the move each failed at first, and work since Hearth was changed: see "A
  field beside the object it belongs in" and "Long ids copied wrong" in
  [Keeping steps short](Keeping-Steps-Short). Asked for the latest email,
  it asked for the newest five, and the server gave them newest first. On
  the calendar, with the prompt's time zone, it asked for the right days,
  and gave the right times once the server gave them in New York's zone
  (see [What to ask](#what-to-ask)). The sign-in still worked 11 days later,
  without a new device code (#250). Asked again that day about a mailbox
  whose newest email was years old, the model searched for that week's mail
  over and over until Hearth stopped it. Not checked: which permissions the
  sign-in screen lists, whether the sign-in ends at some later point, the
  models' answers about a mailbox with recent mail in it, and sending.
  `get-calendar-view` needs a start and an end time, and `list-mail-messages`
  takes Graph's `$filter` and `$search`.
