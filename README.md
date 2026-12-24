# Hearth

A personal assistant on your own computer. It chats in the terminal, works
with your files, runs commands, fetches web pages, keeps a checklist and
remembers your preferences. The model runs on your machine: on an AMD Ryzen AI
NPU served by [Lemonade Server](https://lemonade-server.ai), or on a GPU served
by [Ollama](https://ollama.com).

**What can leave the machine.** Your messages, and the files and output the
model reads, go only to that model server, which is on your own computer
unless you set `HEARTH_BASE_URL` to another one. Hearth reaches other services only
through its tools, and in `ask` mode, the default, it asks before any of
these:

- `web_fetch` sends the URL it fetches.
- `web_search`, offered only with `HEARTH_SEARCH_URL` set, sends the query to
  your SearXNG, which passes it on to search engines.
- `bash` runs the commands you allow, and a command can reach the network
  (`curl`, `git push`, `pip install`).

[MCP servers](https://github.com/JustinGOrefice/Hearth/wiki/MCP-Servers) you
connect add tools that reach wherever their servers do. Their tools ask too,
unless you list them as read-only.
[Voice](https://github.com/JustinGOrefice/Hearth/wiki/Voice) sends nothing you
say anywhere: Hearth asks before it downloads its two models, once, from
Hugging Face.

## Quick start

```bash
uv sync
uv run hearth --doctor   # finds the model server and checks the model
uv run hearth            # start chatting
```

On a Ryzen AI NPU, Hearth uses Lemonade Server; on a graphics card, Ollama.
[Getting started](https://github.com/JustinGOrefice/Hearth/wiki/Getting-Started) has the steps for each, including
WSL's networking.

## Documentation

The documentation is in the [wiki](https://github.com/JustinGOrefice/Hearth/wiki):

- [Getting started](https://github.com/JustinGOrefice/Hearth/wiki/Getting-Started): install Hearth and start chatting
- [Using Hearth](https://github.com/JustinGOrefice/Hearth/wiki/Using-Hearth): commands, permissions, the bash tool, project instructions and memory
- [Configuration](https://github.com/JustinGOrefice/Hearth/wiki/Configuration): the `HEARTH_` settings and flags
- [MCP servers](https://github.com/JustinGOrefice/Hearth/wiki/MCP-Servers): tools from other programs, and signing in to them
- [Home Assistant](https://github.com/JustinGOrefice/Hearth/wiki/Home-Assistant): lights, switches and thermostats (tried on a test instance)
- [Everyday tools](https://github.com/JustinGOrefice/Hearth/wiki/Everyday-Tools): notes, email and calendar
- [Voice](https://github.com/JustinGOrefice/Hearth/wiki/Voice): talk to Hearth and hear its replies, with both models on your computer
- [Running on the NPU](https://github.com/JustinGOrefice/Hearth/wiki/Running-on-the-NPU): Lemonade Server on a Ryzen AI NPU, and the stream fixes it needs
- [Running on a GPU](https://github.com/JustinGOrefice/Hearth/wiki/Running-on-a-GPU): Ollama on an NVIDIA or AMD graphics card, and its results
- [Keeping steps few and short](https://github.com/JustinGOrefice/Hearth/wiki/Keeping-Steps-Short): how the agent keeps small models on task
- [Choosing a model](https://github.com/JustinGOrefice/Hearth/wiki/Choosing-a-Model): the benchmark, its tasks and how the models compare
- [In VS Code](https://github.com/JustinGOrefice/Hearth/wiki/VS-Code): `hearth serve` and `hearth-agent` for VS Code's chat
- [Development](https://github.com/JustinGOrefice/Hearth/wiki/Development): project structure, tests, checks, the review and security automation

The wiki's pages live in [`wiki/`](wiki) and are published when a pull request
that changes them merges, so docs change in the same pull request as the code.

## Security

Report a vulnerability privately, as [SECURITY.md](SECURITY.md) describes.
CodeQL, dependency audits and Dependabot run on every pull request; see
[Development](https://github.com/JustinGOrefice/Hearth/wiki/Development#security-checks).
