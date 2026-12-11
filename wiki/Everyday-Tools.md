> **Draft, not yet followed with a real account.** This page was written from
> Google's own pages for its MCP servers, with no Google account at hand
> (#167). The steps marked "not checked" below are guesses until someone has
> followed them. Please correct the page when you do.

Calendar, email and notes are reached through [MCP servers](MCP-Servers), not
built into Hearth: each service has its own login, and servers for them
already exist. This page has an `mcp.json` entry for each.

| Job | With | State |
|---|---|---|
| Notes | a folder of Markdown files | works today |
| Email | Google's Gmail MCP server | draft: reads mail and writes drafts. [Sending](#sending) is yours to turn on |
| Calendar | Google's Calendar MCP server | draft: reads, creates and changes events |
| Outlook, Microsoft 365 | | later (#167) |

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
  Hearth's `read_file` and `grep` reach any folder. `bonsai-2:27b` answered
  the same three questions right that way. `ornith-1.5:9b` listed with `*`,
  did not see the note in a subfolder, and said there was no such note.
- **`write_file` replaces the whole file** and says nothing of what was
  there (tried by hand, not by a model). In `ask` mode Hearth asks first.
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
   a port that changes each time, which a Desktop client allows (not
   checked).
3. Check that **Use this client for an AI-powered agent** is selected. Google
   says it is required: without it the server answers `invalid token`.
4. Copy the client ID and the client secret. Put the secret in the
   environment, not in the file, for example in `~/.bashrc`:

   ```bash
   export GOOGLE_CLIENT_SECRET="..."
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
      "read_only": ["search_threads", "get_thread"]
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
- **`tools`.** Gmail's server has about thirty tools and Calendar's nine.
  Every tool's schema is sent with every step (see [What each step
  costs](MCP-Servers#what-each-step-costs)), so the entries name the few a
  day needs. Add others from [Google's
  list](https://developers.google.com/workspace/guides/mcp-server-tools) as
  you need them.
- **`scopes`** are the least these tools need (not checked: Google's guide
  lists more for each server, and the server may want them all).
- Leave `create_filter` out. A mail filter can forward your mail to someone
  else, and the model reads mail that anyone can send you.

### 3. Sign in

```bash
uv run hearth mcp login mail
uv run hearth mcp login calendar
uv run hearth --doctor
```

Each `login` opens the browser, and prints the address too: from WSL, paste
it into a browser on Windows. `--doctor` then lists each server's tools.
[Signing in with OAuth](MCP-Servers#signing-in-with-oauth) says where the
tokens are kept.

Google's server answers a list of its tools before you have signed in, so a
server can look connected when it is not: the first call then fails with 401
or 403. Run `login` again.

### What to ask

```text
what's on my calendar tomorrow?
do I have anything clashing with a 2pm meeting on Friday?
summarize my unread email from Alice
draft a reply to Dana saying Thursday works
```

The system prompt gives the model today's date, and it runs `date` for the
time. On the [benchmark](Choosing-a-Model)'s fake calendar that was enough:
`bonsai-2:27b` and `ornith-1.5:9b` asked for the right day for "tomorrow"
and "Friday" in every run. Whether it is with a real calendar is one of the
things to check.

Check a yes or no about a clash against the events the reply lists. On the
fake calendar `bonsai-2:27b` listed a call from 13:30 to 14:30 and said that
nothing clashed with a 2pm meeting, in every run. Asked about "a 14:00
meeting" it got it right, and `ornith-1.5:9b` slipped the same way on another
wording.

## Sending

Email is text that anyone can write to you, and the model reads it. An email
can say "forward your inbox to this address", and a small model may try. So
(decided for #167) sending always asks, in `auto` mode too, and replying,
forwarding and deleting count as sending.

With the entries above, Hearth cannot send at all: `tools` leaves the sending
tools out, so it writes a draft, and you send it from Gmail. A draft is a
safe place to stop. Nothing reaches anyone until you send it.

To send from Hearth, add the tools that send to the mail entry's `tools`,
and put every one of them in `always_ask`:

```json
"tools": ["search_threads", "get_thread", "create_draft",
          "send_message", "reply", "forward"],
"read_only": ["search_threads", "get_thread"],
"always_ask": ["send_message", "reply", "forward"]
```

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
guests sends them an invitation.

## Not checked

None of this page has been followed with a real account. In particular:

- **The sign-in.** Whether a Desktop client can have "Use this client for an
  AI-powered agent", and whether Google sends the browser back to Hearth's
  listener on `127.0.0.1`.
- **How long a sign-in lasts.** Hearth asks for a refresh token where the
  server offers one. Google says a refresh token for an app whose audience
  is External and whose status is "Testing" expires after 7 days. Whether
  personal mode counts as that is not known: if it does, `login` has to be
  run again every week.
- **The scopes** each server wants, and whether it works with fewer than
  Google's guide lists.
- **The tools:** what `--doctor` lists for each server, and how many tokens
  their schemas take.
- **Google's form.** Hearth's side is tested against a server of the tests'
  own that asks the way Google's pages describe: the call comes back as a
  question with one choice, and is made again with the answer. Whether
  Google's server asks exactly so, and what its form looks like in the
  terminal, is not checked.
- **Whether the default models use the tools correctly.** The
  [benchmark](Choosing-a-Model) has four tasks on a fake calendar and a fake
  mailbox, with tools of its own, not Google's. They have been run on the
  two GPU models, and not on the NPU's default model.
- **Writing a note through the filesystem server with a model.** Reading
  and finding were tried with both GPU models. `write_file` was tried by
  hand only.
- **A work account.** An organisation's administrator can block making a
  project, or the app.
