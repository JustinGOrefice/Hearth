# Security policy

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Report them privately through GitHub instead:
[**Report a vulnerability**](https://github.com/JustinGOrefice/Hearth/security/advisories/new)
(Security tab → Advisories → Report a vulnerability).

Include what you found, how to reproduce it, and what an attacker could do with it.
You should get a reply within 7 days. Once a fix is released, you'll be credited in the
advisory unless you'd rather not be.

## Supported versions

Only the latest commit on `main` gets security fixes.

## Scope

Hearth runs a model's tool calls on your computer, so these are in scope:

- A way past the permission checks: a command, edit or web request that runs without
  asking in `ask` mode, runs at all in `readonly` mode, or gets past the always-blocked
  commands.
- A command that counts as read-only but can change something.
- An "always" answer that covers more than the command it was given for.
- Text the model reads (a file, a web page, a command's output) that gets a tool call run
  without the permission it needs, or saved to memory without asking.
- A web page, or anything other than an editor on this computer, that can get
  `hearth serve` to answer it, or another computer that can get the `hearth-agent`
  agent to run. The server listens on 127.0.0.1 unless started with `--host`, checks
  the Host header and refuses requests from browsers. The agent answers only requests
  made on this computer, and runs in `readonly` mode unless the server was started in
  `auto`. With `--host`, other computers using the plain model is intended.
- Leaked secrets anywhere in the repository or its history.
- A tool from an MCP server that runs without the permission its entry in
  `mcp.json` gives it, an OAuth token written anywhere but the keyring or the
  user-only file in `~/.hearth/mcp-auth`, or a token or `${VAR}` value in
  `HEARTH_DEBUG_LOG`.

Out of scope:

- What an MCP server does. A server is trusted code you chose to run, with your
  permissions, and its tool descriptions and results can try to steer the model,
  as a web page can. Report those to the server's authors.

- What a model says or does within the permissions you gave it, such as in `auto` mode.
- Vulnerabilities in Lemonade, Ollama or the models themselves. Report those upstream.
- Vulnerabilities in third-party dependencies that are already public. Dependabot tracks
  those. Do report them if Hearth uses the dependency in an exploitable way.
