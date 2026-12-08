A personal assistant that runs entirely on your own computer. It chats in the
terminal, reads and edits files, runs commands, fetches web pages, keeps a
checklist and remembers your preferences, using a local model: on an AMD Ryzen
AI NPU served by [Lemonade Server](https://lemonade-server.ai), or on a GPU
served by [Ollama](https://ollama.com). Nothing leaves the machine unless you
ask it to fetch a URL.

## Pages

- [Getting started](Getting-Started): install Hearth and start chatting
- [Using Hearth](Using-Hearth): commands, permissions, the bash tool, project instructions and memory
- [Configuration](Configuration): the `HEARTH_` settings and flags
- [Running on the NPU](Running-on-the-NPU): Lemonade Server on a Ryzen AI NPU, and the stream fixes it needs
- [Running on a GPU](Running-on-a-GPU): Ollama on an NVIDIA or AMD graphics card, and its results
- [Keeping steps few and short](Keeping-Steps-Short): how the agent keeps small models on task
- [Choosing a model](Choosing-a-Model): the benchmark, its tasks and how the models compare
- [In VS Code](VS-Code): `hearth serve` and `hearth-agent` for VS Code's chat
- [Development](Development): project structure, tests, checks, the review and security automation

These pages live in the repository's [`wiki/`](https://github.com/JustinGOrefice/Hearth/tree/main/wiki) folder and are published here when a pull request that changes them merges. Edit them there, not on this site: a change made here stops the next publish.
