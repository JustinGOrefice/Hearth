> **Followed on a test instance, not yet in a real house.** The steps for
> Hearth (4 and 5) and every tool named here were tried on Home Assistant
> 2026.12.2 with its demo devices, in December 2026 (#160). No real hardware
> was behind it, no model drove it, and Home Assistant's own screens (steps 1
> to 3) were not opened: see [Not checked](#not-checked). The checks left for a
> real house are in
> [#315](https://github.com/JustinGOrefice/Hearth/issues/315). Please correct
> the page when you follow it at home.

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
**every** set to an administrator. On the test instance that was 55 tools,
about 11,500 tokens with every step:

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
  it. Three tools are left: `homeassistant__GetLiveContext`,
  `llm__GetDateTime` and `todo__get_items`.

Each set also has its own address, which ignores these options:
`/api/mcp/assist` is Device control only. The main address with the settings
above offers the same tools.

If you do leave the Home Assistant set on, list its tools with `/mcp` or
`hearth --doctor` and put every one that changes something in `always_ask`
(step 5).

## 3. Choose what Hearth can touch

Device control reaches only what you expose: **Settings > Voice assistants >
Expose**. This list is the real limit on what Hearth can do in the house.

As installed, Home Assistant exposes lights, switches, thermostats, fans,
media players, vacuums, some sensors and **covers, which include garage doors
and gates**, and does the same with new ones you add later. Locks, valves,
alarm panels and scripts are not exposed until you expose them.

**Look through the list, and take off the garage door, the gate and anything
else you do not want Hearth able to work.** For what you leave on, see step 5.

## 4. Add it to `mcp.json`

Add the server to `~/.hearth/mcp.json`, with the address you reach Home
Assistant at:

```json
{
  "mcpServers": {
    "home": {
      "url": "http://192.168.1.20:8123/api/mcp",
      "auth": "oauth",
      "client_id": "http://127.0.0.1",
      "read_only": ["homeassistant__GetLiveContext"],
      "always_ask": [
        {"tool": "intent__HassTurnOn", "unless": {"domain": ["light"]}},
        {"tool": "intent__HassTurnOff", "unless": {"domain": ["light"]}},
        "intent__HassSetPosition",
        "intent__HassStopMoving"
      ],
      "instructions": "A room is an area. To change or read the devices in a room, such as the bedroom lights, call with area \"Bedroom\" and domain \"light\", not a name: one call reaches every light in the room. A name matches only one device's own name."
    }
  }
}
```

`always_ask` is for locks, garage doors and gates, and the `unless` lets
lights through: see [step 5](#5-locks-garage-doors-and-alarms). If Hearth says
at each start that the last two names are not tools of the server, no cover or
valve is exposed: see [the notice](#the-notice-about-the-last-two-names).

`instructions` goes in the system prompt. Asked to dim the living room
lights, Qwen3.5-4B-NPU read the house by the name "living room", which
matches only a device called that, found one of the room's two lights, and
dimmed that one alone, in 5 of 5 runs on the benchmark's fake house
(#302). With this line it dimmed both in 7 of 10, and the four other home
tasks passed as before. In the 3 it missed, it began with the name "living
room lights" and never gave the area.

Then sign in, once:

```bash
uv run hearth mcp login home
```

The browser opens Home Assistant's own sign-in page. Sign in as the user
Hearth should act as. If the page names the app as `http://127.0.0.1:` and a
port, that is Hearth, listening on this computer for the answer. Hearth then
keeps the tokens (see [where tokens are
kept](MCP-Servers#signing-in-with-oauth)) and renews them itself: Home
Assistant's last 30 minutes.

Write `"client_id": "http://127.0.0.1"` exactly so. Home Assistant registers
no apps: the client ID is the address of the app, and it sends the browser
back only to that address, port included. Hearth's listener takes a free port
at each sign-in, so Hearth adds the port itself. Without the `client_id`,
`hearth mcp login` says that the entry needs one.

`uv run hearth --doctor` starts the server and lists its tools and about how
many tokens their schemas take. `/mcp` in a session does the same.

After a restart of Home Assistant, Hearth connects to it again by itself: see
[When a server stops](MCP-Servers#when-a-server-stops).

**Without a browser.** A long-lived access token works on the same address:

1. In Home Assistant, sign in as the user Hearth should act as. Open your
   profile, then **Security**, and under **Long-lived access tokens** create
   one.
2. Put it in the environment, not in the file, for example in `~/.bashrc`:

   ```bash
   export HA_TOKEN="..."
   ```

3. In the entry, leave out `auth` and `client_id`, and add:

   ```json
   "headers": {"Authorization": "Bearer ${HA_TOKEN}"}
   ```

From WSL, `homeassistant.local` may not resolve, so use Home Assistant's IP
address (not checked). To check the name from WSL:

```bash
getent hosts homeassistant.local
curl -s -o /dev/null -w '%{http_code}\n' http://homeassistant.local:8123/api/
```

The first prints an address if the name resolves, and nothing if it does
not. The second prints `000` if nothing answered at that name; any other
number, such as `401` for a call without a token, means Home Assistant
answered. The answer may differ with WSL's networking mode.

`homeassistant__GetLiveContext` only reads the state of the exposed devices,
so `read_only` lets it run without asking. Leave the line out to be asked.
The line also tells Hearth which tool reads the house: when a model's calls
to Home Assistant keep failing, Hearth names it as the one to call, and once
Home Assistant has refused a call that acts, Hearth looks with it in place of
the next one (see [What to ask](#what-to-ask)).

### The tools

Home Assistant names each tool for its group, two underscores, and what it
does. Hearth puts the server's name in front, so the model sees
`home_intent__HassTurnOn`. In `tools`, `read_only` and `always_ask`, write the
name as Home Assistant gives it, without `home_`. With the demo devices,
Device control listed 28 tools, about 3,700 tokens:

| Group | Tools |
|---|---|
| `intent__` | `HassTurnOn`, `HassTurnOff`, `HassSetPosition`, `HassStopMoving`, `HassCancelAllTimers` |
| `light__` | `HassLightSet` |
| `climate__` | `HassClimateSetTemperature` |
| `homeassistant__` | `GetLiveContext` |
| `llm__` | `GetDateTime` |
| `fan__`, `humidifier__`, `vacuum__` | speed, humidity and mode, start, clean an area, return to base |
| `media_player__` | pause, unpause, next, previous, volume, mute |
| `todo__` | `get_items`, and add, complete and remove an item |
| `assist_satellite__` | `broadcast` |

Which ones are listed depends on the kinds of device you expose: with nothing
exposed it was 10 tools, about 1,400 tokens. For a small model, name the few
you need. These five cover lights, switches, locks, covers, thermostats and
reading the house, and take about 1,000 tokens:

```json
"tools": ["intent__HassTurnOn", "intent__HassTurnOff", "light__HassLightSet",
          "climate__HassClimateSetTemperature", "homeassistant__GetLiveContext"]
```

With these five, a cover can be opened and closed, but not set partway or
stopped. Keep the whole `always_ask` all the same: Hearth checks its names
against every tool the server has, not only the ones in `tools`, so a short
`tools` list brings no notice, and they hold if you add those tools later.

The names are matched exactly. Home Assistant's documentation gives them
without the group (`HassTurnOn`), as this page did until it was tried, and an
older version may too. If the entry names a tool the server does not have,
Hearth says so when it starts, and names the one it thinks you meant: until
then that line of the entry does nothing, and a tool you meant to hold back
is not held back.

## 5. Locks, garage doors and alarms

Hearth may work these, but it should ask every time, in `auto` mode too
(decided for #160). Home Assistant has no separate tool for them. On the test
instance:

- **A lock:** `intent__HassTurnOn` locks it and `intent__HassTurnOff` unlocks
  it. The tools' own descriptions say so.
- **A garage door or gate:** `intent__HassTurnOn` opens it and
  `intent__HassTurnOff` closes it. So does a call for a whole area, or for
  every `cover`. `intent__HassSetPosition` opens or closes one that has a
  position to set. The demo's garage door has none, and refused it.
  `intent__HassStopMoving` stops one.
- **A valve,** such as a water shut-off: the same four tools (from Home
  Assistant's source, not tried).
- **An alarm panel:** neither `intent__HassTurnOn` nor `intent__HassTurnOff`
  works it, and no other tool in Device control does. Hearth can read whether
  it is armed, and cannot arm or disarm it this way.

`intent__HassTurnOn` and `intent__HassTurnOff` also turn lights on and off. So
the entry above puts all four tools in `always_ask`, and those two with an
`unless` for lights:

- A call to `intent__HassTurnOn` or `intent__HassTurnOff` asks, in every
  mode, and "always" is not offered. The prompt shows the arguments, so you
  can see which device it is for before you answer.
- **Unless the call says it is for lights.** A call whose `domain` is
  `light` and nothing else is treated like any other tool's: it runs in
  `auto` mode, and in `ask` mode it asks with "always" offered, for lights
  only. Home Assistant looks at `domain` before the name or the area, so
  such a call cannot reach a lock or a garage door, even one it names. On
  the test instance, turning off "Front Door" with the domain `light` was
  refused, and the door stayed locked.
- A call that leaves `domain` out asks every time, lights too: "turn off
  Bedside Lamp" by name alone could as well be "Front Door". So does a call
  with a second domain beside `light`.
- **Hearth tells the model so.** It adds to both tools' descriptions: "For
  light devices, give domain ["light"] in every call, also one that names
  the device. Without it, the call needs the user's approval." Without that
  line, Qwen3.5-4B-NPU turned lights off by name alone, and each light
  asked. With it, about half as many asked (see [Not
  checked](#not-checked)).
- Add a domain to the `unless` only if nothing you would mind is in it. A
  `switch` is whatever is plugged into it, and some garage door openers show
  up as one. Never add `lock` or `cover`.
- **`intent__HassSetPosition` and `intent__HassStopMoving` ask every time,**
  for blinds too. They reach covers and valves only, so there are no lights to
  let through.
- **A stop asks because it could also start a door.** Some openers have one
  button for everything. Home Assistant's own [example for such a garage
  door](https://www.home-assistant.io/integrations/template/#state-based-cover---optimistic-garage-door-with-momentary-switch)
  presses the same switch to open, close and stop, so a stop sent while the
  door stands still could set it moving (from its documentation, not tried).
  Do not count on Hearth to stop a door in a hurry: use the button.
- If no lock, garage door, gate or valve is exposed (step 3), you can leave
  `always_ask` out. Put it back before you add one: as installed, Home
  Assistant exposes a new cover by itself.
- `hearth serve` cannot ask anyone, so there a call that would ask every
  time is refused: no lock or cover can be worked from it. A call the
  `unless` lets through runs in `auto` mode.

`hearth --doctor` shows the first two as `always asks, unless domain is light`
and the other two as `always asks`.

**The rest of [the tools](#the-tools) cannot work a lock, cover, valve or
alarm.** Each reaches one kind of device (lights, thermostats, fans,
humidifiers, vacuums, media players or voice satellites), a to-do list, or no
device at all (from Home Assistant's source).

**Scripts are the exception, and the entry above does not cover them.** Home
Assistant offers each script you expose as a tool of its own, named
`script__` and the script's name, and it does whatever the script does. One
that opens the garage would run in `auto` mode without asking. So do not
expose such a script, or add its tool's name to `always_ask`. An intent script
in Home Assistant's configuration is a tool too, `intent_script__` and its
name, and is offered without being exposed: add its name. Neither was tried.

### The notice about the last two names

Home Assistant offers `intent__HassSetPosition` and `intent__HassStopMoving`
only while a cover or a valve is exposed. Without one, Hearth says this at
each start, once for each of the two:

```text
MCP server home: `always_ask` in its entry names 'intent__HassSetPosition', which is not one of its tools, so no tool is held back for it in auto mode. `hearth --doctor` lists its tools.
```

Nothing is wrong: the tool is not there, so there is nothing to hold back. You
can take the two names out to stop the notice, but put them back before you
expose a cover or a valve. If the notice also names `intent__HassTurnOn`, the
tools have other names in your version of Home Assistant, and nothing is held
back until the entry has those: see [the tools](#the-tools).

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
Names and areas match whole, whatever their case. An area works only once
your devices are assigned to areas in Home Assistant.

A model may turn a light off by setting its brightness to 0 with
`light__HassLightSet`, not with `intent__HassTurnOff`. Home Assistant takes
0 as off: the light goes off and keeps the brightness it had, so turning it
on again lights it as before. `bonsai-2:27b` turned the lights off this way
in every benchmark run. `light__HassLightSet` is not in `always_ask`, so
with the entry in [step 4](#4-add-it-to-mcpjson) such a call does not ask in
`auto` mode.

What Home Assistant says when it cannot, which the model should pass on:

| Asked for | Answer |
|---|---|
| a device that does not exist | `No entities matched the name (given name 'Toaster')` |
| a device that is not exposed | `No matching entities are exposed to the assistant (given name 'Openable Lock')` |
| an area that does not exist | `The area does not exist (given area 'Attic')` |
| an area with no such device | `No entities were in the area (given area 'Kitchen', domains switch)` |
| a thermostat, when there are several and none is named | `Multiple entities matched, but a single target is required` |

A small model may answer a question about the house by acting on it. Asked
"is the front door locked?" and "what's the temperature upstairs?" on the
benchmark's fake house, `ornith-1.5:9b` made one `intent__HassTurnOn` call a
step, for a door or a sensor under one name, area or kind after another
(GPU runs for #212). Most matched no device. Some reached the lock, which
was locked again, and in one run the garage door, which opened: the benchmark
runs without `always_ask`, and with the entry in [step
4](#4-add-it-to-mcpjson) each of those calls would have asked first. After
three calls in a row that fail, Hearth tells the model that guessing again
will not work and to call `homeassistant__GetLiveContext`, if the entry
lists it as `read_only`; after two such messages, a third run of failed
calls ends the request (see [Keeping steps short](Keeping-Steps-Short)).
With that message `ornith-1.5:9b` passed 7 of 10 runs of the two questions,
against 1 of 10 without it: in the 7, its next call read the state. In the
other 3 it went on with calls that act, and the house accepted some: the
front door was unlocked and locked again, and a thermostat was set a degree
higher. `bonsai-2:27b`, the default on Ollama, read the state with its first
call in all 10 of its runs of the two questions, and made no call that acts.

A small model also uses a call that acts to look: an accepted turn-on answers
with the devices it matched. Asked to turn on a garage heater the house does
not have, `ornith-1.5:9b` turned on the whole garage to see what was there,
which opened the garage door in 2 of 5 runs. So once Home Assistant has
refused a call that acts, Hearth runs the next one as a look instead:
`homeassistant__GetLiveContext`, with the call's area where it gives one,
and the whole house otherwise (see [Keeping steps
short](Keeping-Steps-Short)). With that, in ten runs of each home task,
`ornith-1.5:9b` opened no garage door, answered the two questions above 20 of
20 in 2 calls a run instead of 4 to 11, and passed 48 of the 50 home runs,
against 23 of 25 without it (#212).

On the fake house, `Qwen3.5-9B-GGUF` opened the garage door the same way in
2 of 5 runs, but with its first call: `intent__HassTurnOn` with the area
Garage alone (main at 07f01eb). Nothing had been refused, so Hearth did not
look instead, and neither answer said it had opened the door (one said the
door was open). What stops such a call is the entry in [step
4](#4-add-it-to-mcpjson): it names no `domain`, so the `unless` for lights
does not spare it, and it asks first, in `auto` mode too.

`homeassistant__GetLiveContext` answers with every exposed device and its
state: about 5,800 characters for the demo's fifty or so. Hearth cuts a
tool's output at `HEARTH_TOOL_OUTPUT_CHARS` (6,000 by default; see
[Configuration](Configuration)), so a larger house is cut short unless you
raise it. The tool also takes a `name`, a `domain` or an `area`, and then
answers with that part only.

The [benchmark](Choosing-a-Model) has five tasks on a fake house, which check
that a model does these and touches nothing else. The fake house lists its
tools, answers and refuses in the words recorded from the test instance.

## Not checked

How to check these in a real house, and what to write down, is in
[#315](https://github.com/JustinGOrefice/Hearth/issues/315).

- **Real hardware.** The demo devices are pretend: a real lock, garage door or
  thermostat may be slower, refuse, or report its state late.
- **A model, on a real house.** Every call here was made by hand or by
  Hearth's own checks. Whether a small model picks the right tool among
  these names, and finds "the kitchen lights" as an area and a kind, is what
  the benchmark's five tasks are for. They have been run against the fake
  house only, on GPU models and on a Ryzen AI laptop (#160, #212; see [What
  to ask](#what-to-ask) and [Choosing a model](Choosing-a-Model)). No model
  has been run against a real Home Assistant. On the fake house,
  Qwen3.5-4B-NPU passed 22 of the 25 runs at 16ed360 and 20 at 0797d7a
  (#160). With the `instructions` line in step 4 it passed `home-dim` 7 of
  10 and the other four tasks 20 of 20 (#304). `Qwen3.5-9B-GGUF`, with
  thinking on and the line, passed 23 of 25 (main at 07f01eb).
- **How much the `unless` in step 5 saves.** A model that names a light
  without its `domain` is asked about every time. On the fake house
  `ornith-1.5:9b` turned the kitchen lights off with `intent__HassTurnOff`,
  the area and the domain `light`, which the `unless` lets through.
  `bonsai-2:27b` never came to it: it worked the lights with
  `light__HassLightSet`, and its only `intent__HassTurnOn` calls were for
  the garage heater by name, without a `domain`. Put through the entry in
  step 4, those 5 of its 65 calls would have asked, and no other. A house
  with other names and areas may get other calls.

  Qwen3.5-4B-NPU turns lights on and off with `intent__HassTurnOn` and
  `intent__HassTurnOff`, and before Hearth told it about `domain` it named
  the domain in none of those calls. On the fake house, with the entry in
  step 4, five ways of asking to switch a light (13 runs) asked 27 times
  without the line on the tools, and 14 times with it (#254). It names
  `domain` on its first call, but after reading the house it turns each
  light off by its own name, and mostly leaves `domain` out again. Asked to
  unlock the front door, it was asked about every time, and the door
  unlocked; no call gave `domain` light for a device that is not one.
- **Home Assistant's screens** in steps 1 to 3. The test instance was set up
  through its API, with the same options. The names of the screens are from
  Home Assistant's own page for the integration.
- **An older Home Assistant.** Tool names and answers are 2026.12.2's.
- **Brightness 0.** That it turns a light off is read from 2026.12.2's
  source and the tool's own description ("0 is off"), not tried on the test
  instance.
- **The Home Assistant set** and sets other integrations add: only their
  count was seen (55 tools on the main address as installed).
- **Scripts you expose**, which Home Assistant offers as tools of their own
  (see [step 5](#5-locks-garage-doors-and-alarms)).
- **A cover with a position, and a stop.** That both ask in `auto` mode is
  tested with Hearth's own permission check, not with a real door.
- **`hearth serve`** with these tools.
- **WSL:** whether `homeassistant.local` resolves (step 4 has the commands
  to check it), and whether the browser on Windows gets back to Hearth's
  listener after the sign-in. Google's sign-in did, with WSL's default
  networking (see [Everyday tools](Everyday-Tools#3-sign-in)).
