> **Draft, not yet followed on a real Home Assistant.** This page was written
> from Home Assistant's own page for the integration and from its source, with
> no instance at hand (#160). The steps marked "not checked" below are guesses
> until someone has followed them. Please correct the page when you do.

Hearth can work the lights, switches, thermostats and other devices of a
[Home Assistant](https://www.home-assistant.io) house through Home Assistant's
own MCP server. Nothing new is installed in Hearth: Home Assistant is one entry
in `mcp.json` (see [MCP servers](MCP-Servers)).

Hearth does not talk to Google Home or Alexa: neither offers a supported way
for a program to control your own devices. Home Assistant controls most of the
same devices, often without leaving your network.

## 1. Turn on the integration

In Home Assistant (2025.2 or later):

1. **Settings > Devices & services > Add Integration**, search for **Model
   Context Protocol** and select it.
2. **Settings > System > AI** lists the server's URLs. Next to the main URL,
   select **Copy URL**. It ends in `/api/mcp`.

## 2. Decide what the main address opens

This is the step that decides what Hearth can reach, so do it before the
first sign-in. Home Assistant groups its tools into sets:

| Set | What it reaches |
|---|---|
| Device control | reads and controls the entities you expose to voice assistants, and nothing else |
| Home Assistant | reads all entities, logs and history, and your automations, scripts and scenes, and can call any action. Administrators only |
| others | integrations can add their own (KNX does) |

The main address, `/api/mcp`, has four options, and as installed it opens
**every** set to an administrator:

| Option | As installed | What it does |
|---|---|---|
| Expose all AI tools | on | the main address offers every set, including sets added later |
| AI tools | | the sets it offers when the option above is off |
| Require an administrator account | on | only administrators can use the main address |
| Read-only | off | only tools marked as not changing anything are offered |

For Hearth, the suggested setting is:

- **Expose all AI tools: off**, and under **AI tools** only **Device
  control**. A small model chooses worse among many tools, every tool's
  schema is sent with every step (see [What each step
  costs](MCP-Servers#what-each-step-costs)), and the Home Assistant set can
  do anything an administrator can.
- **Require an administrator account: off**, once only Device control is
  offered, so Hearth can sign in as a user who is not an administrator.
- **Read-only: on** if you only want to ask about the house and never change
  it.

Each set also has its own address, which ignores these options:
`/api/mcp/assist` is Device control only. The main address with the settings
above offers the same tools.

If you do leave the Home Assistant set on, list its tools with `/mcp` or
`hearth --doctor` and put every one that changes something in `always_ask`
(step 5).

## 3. Choose what Hearth can touch

Device control reaches only what you expose: **Settings > Voice assistants >
Expose**. This list is the real limit on what Hearth can do in the house.

**Do not expose locks, garage doors or alarm panels unless you want Hearth
able to work them.** If you do expose them, see step 5.

## 4. Add it to `mcp.json`

Home Assistant's page describes signing in with OAuth. Hearth's sign-in has
not been tried with Home Assistant and may not work as it is (see [Not
checked](#not-checked)), so this entry uses a long-lived access token instead:

1. In Home Assistant, sign in as the user Hearth should act as. Open your
   profile, then **Security**, and under **Long-lived access tokens** create
   one.
2. Put it in the environment, not in the file, for example in `~/.bashrc`:

   ```bash
   export HA_TOKEN="..."
   ```

3. Add the server to `~/.hearth/mcp.json`:

   ```json
   {
     "mcpServers": {
       "home": {
         "url": "http://192.168.1.20:8123/api/mcp",
         "headers": {"Authorization": "Bearer ${HA_TOKEN}"},
         "read_only": ["GetLiveContext"],
         "always_ask": ["HassTurnOn", "HassTurnOff"]
       }
     }
   }
   ```

4. `uv run hearth --doctor` starts the server and lists its tools and about
   how many tokens their schemas take. `/mcp` in a session does the same.

Use the address you reach Home Assistant at. From WSL, `homeassistant.local`
may not resolve, so use its IP address (not checked).

`GetLiveContext` only reads the state of the exposed devices, so
`read_only` lets it run without asking. Leave the line out to be asked.

## 5. Locks, garage doors and alarms

Hearth may work these, but it should ask every time, in `auto` mode too
(decided for #160). Home Assistant has no separate tool for them. Its own
instructions to a model say: "Use HassTurnOn to lock and HassTurnOff to unlock
a lock." The same two tools turn lights on and off, and are expected to open
and close a garage door (not checked).

So the entry above puts both in `always_ask`:

- Every call to `HassTurnOn` and `HassTurnOff` asks, in every mode, and
  "always" is not offered. The prompt shows the arguments, so you can see
  which device it is for before you answer.
- The cost is that lights ask every time too. If no lock, garage door or
  alarm is exposed (step 3), you can leave `always_ask` out.
- `hearth serve` cannot ask anyone, so there a tool in `always_ask` is
  refused.

Letting "always" cover a tool and a target, so that lights can be allowed
while locks keep asking, is open in #160.

## What to ask

```text
turn off the kitchen lights
dim the living room to 30%
is the front door locked?
what's the temperature upstairs?
```

Home Assistant finds devices by name, by area, or by both with a kind of
device (`light`, `switch`, `lock`, `climate`, `cover`). "The kitchen lights"
is the area Kitchen and the kind `light`, not a device named "kitchen lights".
A request for a device that is not exposed should get an error, which the
model should pass on.

The [benchmark](Choosing-a-Model) has five tasks on a fake house, which check
that a model does these and touches nothing else.

## Not checked

None of this page has been followed on a real instance. In particular:

- **Whether a long-lived access token works on `/api/mcp`.** Home Assistant's
  API takes one as a `Bearer` header, but the integration's page speaks only
  of OAuth.
- **OAuth.** Home Assistant does not let a client register itself (RFC 7591),
  which is how `hearth mcp login` sets itself up. Its page says the client ID
  is the base address of the app, and that the redirect address must share
  the client ID's scheme and domain. Hearth's redirect is
  `http://127.0.0.1:<port>/callback`, at a port that changes each time. To
  try: `"auth": "oauth"` with `"client_id": "http://127.0.0.1"`, then
  `hearth mcp login home`. If the port has to match too, this needs a change
  in Hearth.
- **The tools.** The names, arguments and results here, and in the benchmark's
  fake house, were written from Home Assistant's documentation and source,
  not recorded from an instance: `HassTurnOn`, `HassTurnOff`, `HassLightSet`,
  `HassClimateSetTemperature`, `GetLiveContext`. A real instance offers more
  (one for each of its intents, and one for each exposed script). Record what
  `--doctor` lists, and its token count: above about 2,000 tokens, name the
  few you need under `tools`.
- **How long `GetLiveContext`'s answer is** for a typical house. Hearth cuts a
  tool's output at `HEARTH_TOOL_OUTPUT_CHARS` (6,000 by default; see
  [Configuration](Configuration)).
- **Locks, garage doors and alarm panels:** whether `HassTurnOn` and
  `HassTurnOff` reach all three, and whether another tool does.
- **WSL:** whether `homeassistant.local` resolves.
