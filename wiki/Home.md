A personal assistant on your own computer. It chats in the terminal, works
with your files, runs commands, fetches and searches web pages, keeps a checklist and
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
- A tool of an [MCP server](MCP-Servers) you added sends its arguments to
  that server, which may be on another computer, as Google's mail server is.
  A tool you listed under `read_only` runs without asking.

[Voice](Voice) sends nothing you say anywhere: its two models run on your
computer. Hearth asks before it downloads them, once, from Hugging Face.

## Pages

- [Getting started](Getting-Started): install Hearth and start chatting
- [Using Hearth](Using-Hearth): commands, permissions, the bash tool, project instructions and memory
- [Configuration](Configuration): the `HEARTH_` settings and flags
- [MCP servers](MCP-Servers): tools from other programs, and signing in to them
- [Home Assistant](Home-Assistant): lights, switches and thermostats (tried on a test instance)
- [Everyday tools](Everyday-Tools): notes, email and calendar (a draft)
- [Voice](Voice): talk to Hearth and hear its replies, with both models on your computer (tried in parts)
- [Running on the NPU](Running-on-the-NPU): Lemonade Server on a Ryzen AI NPU, and the stream fixes it needs
- [Running on a GPU](Running-on-a-GPU): Ollama on an NVIDIA or AMD graphics card, and its results
- [Keeping steps few and short](Keeping-Steps-Short): how the agent keeps small models on task
- [Choosing a model](Choosing-a-Model): the benchmark, its tasks and how the models compare
- [In VS Code](VS-Code): `hearth serve` and `hearth-agent` for VS Code's chat
- [Development](Development): project structure, tests, checks, the review and security automation

These pages live in the repository's [`wiki/`](https://github.com/JustinGOrefice/Hearth/tree/main/wiki) folder and are published here when a pull request that changes them merges. Edit them there, not on this site: a change made here stops the next publish.
