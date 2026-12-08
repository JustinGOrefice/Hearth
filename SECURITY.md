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
- A web page, another computer, or anything other than an editor on this computer that
  can reach `hearth serve` and get the model or the `hearth-agent` agent to run. The
  server listens on 127.0.0.1 only, checks the Host header and refuses requests from
  browsers. Its agent runs in `readonly` mode unless the server was started in `auto`.
- Leaked secrets anywhere in the repository or its history.

Out of scope:

- What a model says or does within the permissions you gave it, such as in `auto` mode.
- Vulnerabilities in Lemonade, Ollama or the models themselves. Report those upstream.
- Vulnerabilities in third-party dependencies that are already public. Dependabot tracks
  those. Do report them if Hearth uses the dependency in an exploitable way.
