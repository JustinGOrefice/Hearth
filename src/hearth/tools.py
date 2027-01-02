"""Tools the assistant can call, in OpenAI function-calling format.

Descriptions are kept short on purpose: every schema is sent with every request,
and on the NPU each prompt token costs prefill time.
"""

from __future__ import annotations

import bisect
import codecs
import contextlib
import difflib
import errno
import fnmatch
import functools
import glob
import io
import itertools
import json
import locale
import marshal
import math
import ntpath
import os
import posixpath
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from html.parser import HTMLParser
from pathlib import Path, PureWindowsPath
from typing import Any, ClassVar, Literal, NamedTuple
from urllib.parse import unquote

import httpx

from . import line_search, memory, reminders
from .computers import computer_named, other_computer, out_of_share
from .config import encode_text, normalize_search_url, without_controls
from .documents import FORMATS as DOCUMENT_FORMATS
from .documents import (
    MAX_DOCUMENT_BYTES,
    DocumentError,
    document_text,
    is_document,
)
from .llm import LINE_RANGES, alias_note, rename_aliases
from .short_ids import ShortIds

# external: a tool from an MCP server, which can do anything its server does.
Kind = Literal["read", "write", "exec", "network", "memory", "external"]

SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", "htmlcov",
}  # fmt: skip

# Where a device's name ends in a command: at the end, at white space, at a
# character with which the shell ends a word, or at one that closes what the
# command is written inside, as in `sh -c 'ls 2>/dev/null'`, a `...`
# substitution, awk's `{print > "/dev/stderr"}` or a list in JSON or Python.
# Anything else carries the name on, and /dev/null2 is another device.
_NAME_ENDS = r"""(?=$|[\s;|&()<>'"`}\],])"""

# The whole disk or home folder, as rm is given it: /, ~, $HOME, Windows'
# $USERPROFILE, or a drive of Windows, which is /c in Git Bash and /mnt/c in WSL.
# The shell ends the word after it, or a wildcard takes all that is in it.
# _home_path finds the home folder written out.
_EVERYTHING = (
    r"""["']?(/+|(/mnt)?/[a-zA-Z]/*|[a-zA-Z]:[/\\]*|~/*"""
    r"""|\$(HOME|USERPROFILE)/*|\$\{(HOME|USERPROFILE)(:\?[^}]*)?\}/*)"""
    r"""["']?(?=$|[\s;|&()<>*`}\],]|\.\*(?:$|[\s;|&()<>`}\],"'/])|\{(?:[^{}\s]*,)?\.?\*[,}])"""
)
# The program rm, also as /bin/rm, but not the option in `docker run --rm`.
_RM = r"(?<![\w.-])rm"

# Never run these, whatever the permission mode.
BLOCKED_COMMANDS = [
    # rm of everything, with any options (-rf, --recursive, --no-preserve-root).
    # _removes_everything finds it among other names.
    re.compile(_RM + r"[^\S\n]+(-[\w-]*[^\S\n]+)*" + _EVERYTHING),
    # dd onto a device, but not onto /dev/null, /dev/zero or /dev/stdout, which
    # only throw the data away or print it (#80).
    re.compile(r"\bdd\b.*\bof=/dev/(?!(null|zero|stdout)" + _NAME_ENDS + ")"),
    # dd or other output onto a disk by Windows' name for it, \\.\PhysicalDrive0 or
    # \\.\C:, which Git Bash gets whole since #409. In quotes, or each \ doubled.
    re.compile(
        r"""(\bdd\b.*\bof=|>[|&]?\s*)["']?(//|\\{2,4})[.?][/\\]{1,2}"""
        r"(?i:PhysicalDrive\d+|Harddisk\w+|[a-z]:)" + _NAME_ENDS
    ),
    re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
    # Output sent to a device (`>`, `>>`, `&>`, `>|`, `>&`), except to one that
    # cannot hold a disk's data: it throws the text away, prints it, or sends
    # it to a terminal, a serial port, shared memory, the network or, in Git
    # Bash, the Windows clipboard (#156).
    # Under /dev/shm and bash's /dev/tcp and /dev/udp any path will do, unless
    # it has a `..`, which could lead back out to a disk.
    re.compile(
        r">[|&]?\s*/dev/(?!(null|zero|full|u?random|std(in|out|err)|console|tty\w*"
        r"|clipboard"
        r"|(fd|pts)/\d+|(shm|tcp|udp)/(?![^\s;|&()<>]*\.\.)[^\s;|&()<>]*)"
        + _NAME_ENDS
        + ")"
    ),
]
# Quoting, which bash takes off before the command runs: quote marks, the `$`
# of $'...' and $"...", backslashes, and a backslash with the line break it
# joins two lines over.
_QUOTING = re.compile(r"\\\r?\n|\$?[\"']|\\")
# Programs that only run the command given to them. "Always" for one of them
# would cover every command there is, so it covers nothing. The list cannot
# be complete: it holds the ones in common use. The first line is bash's own.
WRAPPER_PROGRAMS = {
    "!", "coproc", "source", ".", "trap",
    "sudo", "doas", "su", "pkexec", "runuser", "env", "bash", "sh", "zsh", "dash",
    "ksh", "fish", "busybox", "toybox", "xargs", "parallel", "nohup", "setsid",
    "time", "timeout", "nice", "ionice", "chrt", "taskset", "stdbuf", "unbuffer",
    "watch", "flock", "script", "strace", "ltrace", "valgrind", "chroot",
    "unshare", "nsenter", "fakeroot", "firejail", "bwrap", "systemd-run", "tmux",
    "screen", "exec", "eval", "command", "builtin", "ssh", "wsl", "cmd", "start",
    "powershell", "pwsh", "csh", "tcsh", "ash", "arch", "setarch", "caffeinate",
    "xvfb-run", "dbus-run-session", "ssh-agent", "run0", "corepack", "cross-env",
    "winpty", "gsudo", "runas", "forfiles", "conhost",
}  # fmt: skip
# A word of a command: quoted and plain parts with no space between them. A quote
# may be left open.
_WORD = r"""(?: \$\$ | \$'(?:\\.|[^'\\])*'? | '[^']*'? | "(?:\\.|[^"\\])*"? | \\.
    | [^\s\\'";|&()<>] )+"""
# The parts of a command: a comment, a heredoc's opening, a word, or a line's end.
_PART = re.compile(
    rf"""(?<![^\s;|&()<>])\#[^\n]* | (?<!<)<<(?!<)-?[^\S\n]*(?P<closes>{_WORD})
    | (?P<word>{_WORD}) | \n""",
    re.DOTALL | re.VERBOSE,
)
_QUOTES = re.compile(
    r"""\$'((?:\\.|[^'\\])*)'?|'([^']*)'?|\$?"((?:\\.|[^"\\])*)"?|\\\r?\n|\\(.)""",
    re.DOTALL,
)
# A redirect with its file, after which a command's arguments go on.
_REDIRECT = re.compile(r"&?[<>]+[&|]?[^\S\n]*[^\s;|&()<>]*")
_COMMAND_ENDS = re.compile(r"[\n;|&]")
_ASSIGNMENT = re.compile(r"\w+=[^(`]*")
# rm, also as /bin/rm, and what it begins after when that is no space: `$(rm`.
_RM_WORD = re.compile(r"(.*[({`!])?(?:[^({`!]*/)?rm")
_RECURSIVE = re.compile(r"-([dfiIvPWx]*[rR]|-r[a-z]*\b)")
_ALL_OF_IT = re.compile(_EVERYTHING)
# More names of a whole drive in Git Bash, whose programs read a backslash as a slash:
# one alone, which `rm -rf build \\` with more names on the next line gives rm, and
# Windows' long form of C:\, which is \\?\C:\ (#409).
_DRIVE_IN_GIT_BASH = re.compile(
    r"([/\\]+|[/\\]{2}[?.][/\\]+[a-zA-Z]:[/\\]*)\**",
)
# Commands that only keep or print a text they are given. In no other text may an
# rm be what it is about: a shell, `python -c` and `ssh` run theirs.
_KEEPS_TEXT = {
    "echo", "printf", "cat", "grep", "cd", "git add", "git commit", "git tag",
    "git push", "git status", "git log", "gh pr", "gh issue",
}  # fmt: skip
# What bash runs inside a text, unless that is in single quotes.
_RUNS_INSIDE = re.compile(r"(?<!\\)(\$\(|`)")
# After one of these, also with other words between, an rm in such a text counts too.
# After another word it is what the text is about: "Say that rm -r takes / too".
_RUN_RM = WRAPPER_PROGRAMS | {
    "find", "docker", "podman", "kubectl", "docker-compose", "then", "do", "else",
    "if", "elif", "while", "until",
}  # fmt: skip


def _unquoted(word: str) -> str:
    """A word of a command as bash hands it on."""

    def inside(part: re.Match[str]) -> str:
        escaped = part[1] or part[3]
        return re.sub(r"\\(.)", r"\1", escaped) if escaped else part[2] or part[4] or ""

    return _QUOTES.sub(inside, word)


def _texts_apart(
    command: str, home: re.Pattern[str]
) -> tuple[str, list[tuple[str, bool]]]:
    """A command with `_` for each text in it, a word with a space or the like or
    a heredoc, and those texts, each with whether bash runs something in it. A word
    that begins with the home folder's path has `~` for it."""
    lines: dict[str, list[int]] = {}  # where they start, to find a heredoc's end
    at = 0
    for line in command.split("\n"):
        lines.setdefault(line.strip("\t\r"), []).append(at)
        at += len(line) + 1
    plain: list[str] = []
    texts: list[tuple[str, bool]] = []
    heredocs: list[str] = []  # opened on this line
    sum_open = False  # in `$((1 << 2))` nothing is opened
    at = 0
    while part := _PART.search(command, at):
        between = command[at : part.start()]
        plain.append(between)
        sum_open = sum_open or "((" in between
        at = part.end()
        if part["closes"]:
            if not sum_open:
                heredocs.append(part["closes"])
        elif part["word"]:
            word = _unquoted(part["word"])
            if path := home.match(word):
                word = f"~{word[path.end() :]}"
            if re.search(r"[\s;|&()<>]", word):
                runs = _RUNS_INSIDE.search(re.sub(r"'[^']*'", "", part["word"]))
                texts.append((word, runs is not None))
                name = re.match(r"\w+=", word)  # as in `X="a b" rm`
                word = f"{name[0] if name else ''}_"
            plain.append(word)
        elif part[0] == "\n":
            plain.append("\n")
            for closes in heredocs:
                starts = lines.get(_unquoted(closes), [])
                if (next_one := bisect.bisect_left(starts, at)) == len(starts):
                    break  # never closed, so what follows may be commands
                text = command[at : starts[next_one]]
                runs = None
                if closes == _unquoted(closes):  # not quoted: bash reads the text
                    runs = _RUNS_INSIDE.search(text)
                    text = re.sub(r"\\([\\$`])", r"\1", text)
                texts.append((text, runs is not None))
                at = command.find("\n", starts[next_one])
                at = len(command) if at < 0 else at
            heredocs, sum_open = [], False
    return "".join(plain) + command[at:], texts


def _home_path() -> re.Pattern[str]:
    """What finds the home folder's path, or that of a folder that holds it, in the
    way of any bash or of Windows, where no other name follows."""
    try:
        home = re.fullmatch(r"([a-zA-Z]:)?/+(.*[^/])", Path.home().as_posix())
    except RuntimeError:  # nobody can tell where it is
        home = None
    if not home:  # or it is a whole drive, which has names enough
        return re.compile(r"(?!)")
    # A space may have a backslash before it.
    *above, name = re.escape(home[2]).replace(r"\ ", r"\\*\ ").split("/")
    user = "(?-i:USER|USERNAME|LOGNAME)"  # /home/$USER is a usual way to write it
    path = rf"[/\\]+(?:{name}|\${user}|\$\{{{user}\}})"
    for folder in reversed(above):
        path = rf"[/\\]+{folder}(?:{path})?"
    start = r"(?<![/\\])"
    if home[1]:  # C:, /c or /mnt/c
        start = rf"(?:{home[1]}|{start}[/\\]+(?:mnt[/\\]+)?{home[1][0]})"
    return re.compile(rf"(?:{start}{path}|~{name})(?![/\\]*\w)", re.IGNORECASE)


def _removes_everything(
    command: str,
    home: re.Pattern[str],
    about: bool = False,
    kept: bool = True,
    inside: int = 0,
) -> bool:
    """Whether an rm that takes folders has the whole disk or home folder among
    the names it is given, as in `rm -rf build ~`. about: this is a text that may
    only be about commands. kept: every command around it only keeps or prints
    its texts. inside: how many quotes or heredocs it is in."""
    command, texts = _texts_apart(command, home)
    for one in _COMMAND_ENDS.split(_REDIRECT.sub(" ", command)):
        words = [w for w in one.split() if not _ASSIGNMENT.fullmatch(w)]
        if not about and (
            program := " ".join(words[:2]).lstrip("$({` ").rstrip(")}` ")
        ):
            kept = kept and not _KEEPS_TEXT.isdisjoint((program, program.split()[0]))
        for at, word in enumerate(words):
            if not (rm := _RM_WORD.fullmatch(word)):
                continue
            before = words[at - 1] if at else "{"
            others = {before, words[0].rsplit("/", 1)[-1]} & _RUN_RM
            if about and not (rm[1] or others or before[-1] in "({`!"):
                continue
            names = words[at + 1 :]
            if any(map(_RECURSIVE.match, names)):
                if any(map(_ALL_OF_IT.match, names)):
                    return True
                # In a text that is only kept, one may just join two lines. One that
                # begins a name can be a script's \n or a pattern such as '\*.pyc'.
                if (
                    not about
                    and any(
                        _DRIVE_IN_GIT_BASH.fullmatch(name)
                        or name[0] != "\\"
                        and _ALL_OF_IT.match(name.replace("\\", "/"))
                        for name in names
                    )
                    and bash_launcher().git_bash
                ):
                    return True
            break
    # Nobody writes a command in quotes inside quotes more than a few times.
    return inside < 4 and any(
        _removes_everything(text, home, kept and not runs, kept, inside + 1)
        for text, runs in texts
    )


# mkfs formats a disk, so it is never run either. A command that only reads,
# such as `grep mkfs notes.txt` or `ls /sbin/mkfs*`, cannot run it, so a
# mention of it there is let through (#80).
_FORMATS_DISK = re.compile(r"\bmkfs(\.\w+)?\b")

# Programs that only read. `env` is left out on purpose: it runs its arguments.
READ_ONLY_COMMANDS = {
    "ls", "cat", "head", "tail", "wc", "pwd", "which", "whoami", "date", "echo",
    "grep", "rg", "file", "stat", "du", "df", "tree", "uname", "printenv",
    "ps", "free", "uptime", "nproc", "id", "basename", "dirname", "realpath",
}  # fmt: skip
# Options that make an otherwise read-only program write files or run commands.
# `rg --hostname-bin` runs the program it names, and `tree -R` writes a
# 00Tree.html into each folder.
UNSAFE_OPTIONS = {
    "date": ("-s", "--set"),
    "file": ("-C", "--compile"),
    "rg": ("--pre", "--hostname-bin"),
    "tree": ("-o", "-R"),
    "find": ("-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fls"),
    # `git log --help` opens the manual, on Windows in a web browser. The last
    # three make git go into submodules, also those that only the history has,
    # with their settings.
    "git": (
        "--output",
        "--help",
        "--submodule",
        "--remerge-diff",
        "--diff-merges",
        # It opens the repository that a file of any name leads to, and the other
        # looks for repositories in the folders that the project ignores.
        "--resolve-git-dir",
        "--ignored",
    ),
}
# Options that make a program open the files that a list names, from a file or
# from a pipe. On Windows these can be on another computer (computer_named), and
# no word of the command shows it.
_NAME_LISTS = {
    "file": ("-f", "--files-from"),
    "wc": ("--files0-from",),
    "du": ("--files0-from",),
    "find": ("-files0-from",),
    "git": ("--stdin",),
}
# One-letter options that take what follows them in the same word as their
# value: `date -Iseconds` asks for a format, and has no `-s` in it.
_VALUE_OPTIONS = {"date": "dfIr"}
# Options whose value is the next word when none is attached. That word is
# not read as options: the `-2 weeks` of `date -d "-2 weeks"` gives no `-s`.
_NEXT_WORD_VALUES = {
    "date": ("-d", "-f", "-r", "--date", "--file", "--reference", "--rfc-3339"),
}
READ_ONLY_GIT = {"status", "log", "diff", "show", "blame", "rev-parse"}
# These git subcommands only read when given no arguments other than these.
READ_ONLY_GIT_LISTING = {
    "branch": {"-a", "-r", "-v", "-vv", "--all", "--remotes", "--verbose",
               "--show-current", "--list"},
    "remote": {"-v", "--verbose"},
}  # fmt: skip
# The settings of a project with which one of READ_ONLY_GIT starts no program and
# fetches nothing: those that git and common tools write, and that people set for
# one project. Any other asks. A list of the harmful ones instead was never
# complete, and one that was missing there started a program.
_GIT_HARMLESS = re.compile(
    r"core\.(?:repositoryformatversion|filemode|bare|logallrefupdates|symlinks"
    r"|ignorecase|precomposeunicode|autocrlf|eol|safecrlf|whitespace|longpaths"
    r"|protectntfs|protecthfs|hidedotfiles|abbrev|quotepath|sparsecheckout"
    r"|sparsecheckoutcone|untrackedcache|fscache|preloadindex|splitindex"
    r"|commitgraph|multipackindex|checkstat|trustctime|compression|bigfilethreshold"
    r"|sharedrepository|commentchar|editor|pager|sshcommand"
    r"|hookspath|fsmonitor)"  # _GIT_QUIET switches these two off
    r"|extensions\.(?:worktreeconfig|objectformat|relativeworktrees)"
    r"|remote\.(?:pushdefault"
    r"|.*\.(?:url|pushurl|fetch|push|mirror|prune|prunetags|tagopt|gh-resolved))"
    r"|submodule\.(?:.*\.)?(?:url|active|branch|ignore|recurse|fetchjobs)"
    r"|diff\.(?:algorithm|colormoved|colormovedws|renames|renamelimit|noprefix"
    r"|mnemonicprefix|context|interhunkcontext|indentheuristic|ignoresubmodules"
    r"|tool|guitool|.*\.(?:binary|xfuncname|funcname|wordregex))"
    r"|merge\.(?:ff|tool|guitool|conflictstyle|renames|stat|log|.*\.name)"
    r"|log\.(?:date|decorate|abbrevcommit|follow|showroot)"
    r"|status\.(?:showuntrackedfiles|short|branch|aheadbehind|renames|relativepaths)"
    r"|gpg\.(?:format|mintrustlevel)|filter\..*\.required|include\.path"
    r"|lfs\.(?:repositoryformatversion|url|locksverify|fetchinclude|fetchexclude"
    r"|allowincompletepush|concurrenttransfers|https?://.*\.(?:access|locksverify))"
    # All of a section: none of them has a part in these commands.
    r"|(?:user|author|committer|branch|commit|tag|pull|push|fetch|rebase|rerere"
    r"|cherrypick|revert|color|advice|alias|init|gc|maintenance|index|pack|feature|url"
    r"|http|credential|gui|gitk|difftool|mergetool|sendemail|format|svn|svn-remote"
    r"|github|gitlab|hub|gerrit|gitflow|git-town|oh-my-zsh)\..*",
    re.DOTALL | re.IGNORECASE,
)
# Settings that are harmless with these values: what `git lfs install --local`
# writes, and where the branches are kept, which can also be an address.
_GIT_HARMLESS_VALUE = re.compile(
    r"extensions\.refstorage\n(?:files|reftable)|"
    r"filter\.lfs\.(?:clean|smudge|process)\n"
    r"git-lfs (?:clean|smudge|filter-process)(?: --skip)?(?: -- %f)?"
)
# With these a git command that only reads starts no hook of a file, no program to
# learn which files have changed, and none in a submodule it need not go into.
_GIT_SWITCHES = {
    "core.hooksPath": "/dev/null",
    "core.fsmonitor": "false",
    "diff.submodule": "short",
    "status.submoduleSummary": "false",
    "log.diffMerges": "separate",
}
# Before such a command. Git LFS fetches no file for it either.
_GIT_QUIET = (
    "export GIT_LFS_SKIP_SMUDGE=1\n__gf_n=${GIT_CONFIG_COUNT:-0}\n"
    + "".join(
        f'export "GIT_CONFIG_KEY_$((__gf_n+{at}))={key}" '
        f'"GIT_CONFIG_VALUE_$((__gf_n+{at}))={value}"\n'
        for at, (key, value) in enumerate(_GIT_SWITCHES.items())
    )
    + f'export "GIT_CONFIG_COUNT=$((__gf_n+{len(_GIT_SWITCHES)}))"\n'
)
# Repositories inside repositories that git_starts looks into, and the seconds it
# takes at most.
_MOST_REPOSITORIES = 200
_MOST_SECONDS = 30
# A name that Windows does not have, or has for another folder. In WSL it can be
# a folder's, and git in Windows knows any name.
_NO_WINDOWS_NAME = re.compile(
    r'[\x00-\x1f"*:<>?\\|\udc80-\udcff]|(?:^|/)(?!\.\.?(?:/|$))[^/]*[. ](?:/|$)'
)
# Options of `git log` that take no value from the next word.
_GIT_LOG_FLAG = re.compile(r"--oneline|--all|--stat|-p|-i|-\d+")
# Anything that can redirect output, run a nested command or start a background
# job makes a command not read-only, whatever its program. In `ls \&& rm x` the
# first & is plain text, and the second starts such a job.
_UNSAFE_SHELL = re.compile(r"[>`\n\r]|<\(|\$\(|\\&|(?<!&)&(?!&)|\b(tee|xargs|sudo)\b")
# Redirects that cannot write a file: to /dev/null (`2>/dev/null`, `>/dev/null`,
# `&>/dev/null`, `>>/dev/null`) or to standard output or error (`2>&1`, `>&2`).
# A file descriptor counts only at the start of a word, as in bash. Words end
# only at a space or tab here (or a newline, which `_UNSAFE_SHELL` refuses), not
# at every `\s`: `ls >&2\fx`, with a form feed, writes the file `2\fx`.
# After a backslash a `>` is plain text, and the `&` behind it ends the command.
# A digit before `&>` is a word of its own, so it stays: it may be a program.
_HARMLESS_REDIRECT = re.compile(
    r"(?<!\\)(?:&>>?|(?:(?<![^ \t;|&()])[0-9])?(?:>>?|>\|))"
    r"[ \t]*/dev/null(?=$|[ \t;|&)])"
    r"|(?<!\\)(?:(?<![^ \t;|&()])[0-9])?>&[12](?=$|[ \t;|&)])"
)
# A command with any of these does more than run one program, so an "always" for
# its program must not cover it.
COMPOUND = re.compile(r"[;&|<>`\n\r]|\$\(")
# What stands between the simple commands of one that counts as read-only.
_SEGMENTS = re.compile(r"&&|\|\||;|\|")
# A whole command in which each `$` is plain text: in single quotes, after a
# backslash, or before one of the characters named here, as in `grep "foo$"` and
# `grep "foo$|bar$"`. Before anything else it starts an expansion, or might.
_PLAIN_DOLLARS = re.compile(
    r"""(?:[^\\'"$]|\\.|'[^']*'|\$(?=[ \t;|&]|\Z)"""
    r"""|"(?:[^\\"$]|\\.|\$(?=["\\/) \t;|&]))*+")*+""",
    re.DOTALL,
)
# Quoted text, in which bash expands no braces and a space ends no word.
_QUOTED = re.compile(r"""\\.|'[^']*'|"(?:[^\\"]|\\.)*+\"""", re.DOTALL)
# What _SEGMENTS finds outside quotes, in the group. What is quoted is matched to
# skip it: `grep "a|b" x` is one command (#411).
_SEPARATOR = re.compile(rf"{_QUOTED.pattern}|({_SEGMENTS.pattern})", re.DOTALL)
# Characters that are syntax to bash and plain letters to shlex. With a
# parenthesis a command can define a function, whose name then runs any program.
# A `<` ends the word before it, so the option in `--comp</dev/null` is `--comp`.
# After a space it hides nothing, as in `wc -l < a.txt`.
_SPLITS_WORDS = re.compile(r"[()]|[^ \t<]<")
# A wildcard outside quotes, in the group. What is quoted is matched to skip it.
_WILDCARD = re.compile(_QUOTED.pattern + r"|([*?\[])", re.DOTALL)
# Stands for such a wildcard in the words of a command, where the quotes that
# tell it from a plain `*` are gone. No command that runs can hold this character.
WILDCARD_MARK = "\0"
# Reading from these, as in `cat < /dev/tcp/HOST/PORT`, makes bash connect.
_NETWORK_FILES = ("/dev/tcp/", "/dev/udp/")
# How a path on another computer begins, wherever it stands in a word. The name
# of none begins with a space, as in `// TODO`.
_COMPUTER_BEGINS = re.compile(r"[\\/]{2,}(?=[^\\/\s])|[\\/]\?\?[\\/]")
# Git Bash shows Windows' own names for things in /proc/sys, and the folders of
# other computers are among them: /proc/sys/Device/Mup/HOST/share. Its /dev/fd
# is in /proc too. In the folder /, a path can begin with proc, also straight
# after an option, as in `-fproc/sys/x`.
_WINDOWS_NAMES = re.compile(r"(?:^-\w*|^|[/=:])(?:proc|fd)/(?:.*/)?sys(?:/|\Z)")
# The folder bash is in, or was in, which can be /: `~+/HOST/x` is //HOST/x there.
_FOLDER_BASH_IS_IN = re.compile(r"~[-+\d]")
# An option with a path in the same word: --file=x, -f/x, -fC:/x, -f../x, -f./x.
_OPTION_BEFORE_PATH = re.compile(
    r"--[^=]*=|-\w+=|-\w(?=[\\/]|[A-Za-z]:)|-\w+?(?=\.\.|\.[\\/])"
)
# An address of a file, which git and others open: file://HOST/share/x is
# //HOST/share/x to them on Windows. Some take one slash as well, and take out each
# `.` and `..`.
_FILE_ADDRESS = re.compile(r"file:(?=[\\/])", re.IGNORECASE)
# What can be one once curl has filled in braces and brackets, as in
# `fil{e}://HOST/x` and `file:///{/HOST}/x`.
_CURL_ADDRESS = re.compile(
    r"(?<![\w.+,{}\[\]-])([\w.+,{}\[\]-]*+):([\\/{}\[\]]\S*+)", re.IGNORECASE
)
_CURL = re.compile(r"(?:.*[\\/])?curl(?:\.exe)?", re.IGNORECASE)
_DOTS_BEFORE_SLASHES = re.compile(r"[\\/]\.{1,2}(?=[\\/]{2})")
# Options of both grep and rg that take no value, or have it with them. With any
# other beside it, // may be a folder: after `-e x`, and before it too, each word
# without an option is one.
_SEARCH_OPTION = re.compile(
    r"-[FHILPUabchilnoqsvwxz]+|-[FHILPUabchilnoqsvwxz]*[ABCm]?\d+"
    r"|--(?:count|ignore-case|line-number|files-with-matches|word-regexp|no-messages"
    r"|only-matching|fixed-strings|invert-match|no-filename|with-filename|hidden)"
    r"|--(?:include|exclude|exclude-dir|glob|type|colou?r|context|max-count)=.*"
)
# Those of one alone: to rg, -r and -E take a value.
_OWN_SEARCH_OPTION = {
    "grep": re.compile(
        r"-[ERFHILPUZabchilnoqrsvwxz]+(?:[ABCm]?\d+)?"
        r"|--(?:recursive|extended-regexp|colou?r)"
    ),
    "rg": re.compile(r"-[FHILNPSUabchilnoqsuvwxz]+|-[tT]\w+|--no-heading"),
}
# Those that take the next word as their value.
_SEARCH_VALUE = {
    "grep": re.compile(
        r"-[ERFHILPUZabchilnoqrsvwxz]*[ABCm]|--(?:include|exclude|exclude-dir)"
    ),
    "rg": re.compile(r"-[FHILNPSUabchilnoqsuvwxz]*[ABCmgtT]|--(?:glob|type|type-not)"),
}
# What the word right before the one searched for can be.
_BEFORE_A_PATTERN = re.compile(r"-[ERFHILPUZabchilnoqrsvwxz]*e|--regexp|--")
# The program sed, however it is named.
_SED = re.compile(r"(?:.*[\\/])?g?sed(?:\.exe)?", re.IGNORECASE)
# As much of a text as is read as one path, so that a long one that holds many
# does not take long.
_LONGEST_PATH = 4096
# Where a sed script can name a file: after r, R, w or W.
_SED_FILE = re.compile(r"[rRwW][ \t]*(?=\S)(?![\\/]{2,}\s)")
# A replacement, as `s/bar//g`, in which an r before // is no command. What is
# after it can be one: `s/a/b/w x` writes a file.
_SED_LINE = r"(?:\d+|\$|/(?:\\.|[^\\/])*/I?)"
_SED_REPLACES = re.compile(
    rf"\s*+(?:{_SED_LINE}(?:\s*+,\s*+{_SED_LINE})?\s*+!?\s*+)?"
    r"s([^\\\s])(?:\\.|(?!\1)[^\\])*\1(?:\\.|(?!\1)[^\\])*\1[gpiIM\d]*\s*",
    re.DOTALL,
)
_CWD_END = "__HEARTH_CWD_END__"
# Between the error for a command that was stopped and what it had printed.
PRINTED_UNTIL_THEN = "[printed until then]"
# A word of a command that ends in a dot, such as `inventory.` or "inventory.".
# It may still be inside a quoted message (`-m "Update the README. Fix typos"`):
# `_starts_an_argument` tells (#79).
_CUT_NAME = re.compile(r"(?<!\S)(['\"]?)([\w./-]*\w\.)\1(?=$|[\s;|&)])")
# Before such a name, something that runs in another folder: `cd src && ...`,
# `pushd`, `git -C dir`, `make -C dir`.
_CHANGES_FOLDER = re.compile(r"(?<![\w-])(cd|pushd)(?!\S)|(?<!\S)-C(?!\S)")
# A search, whose pattern `inventory.` is meant as written, anywhere in the
# command that the name is part of (after the last ; & | or opening bracket),
# so `git grep` and `xargs grep` too.
_SEARCH_PROGRAM = re.compile(
    r"(^|[;&|(])[^;&|()]*(?<![\w./-])(grep|egrep|fgrep|rg|ag)(?!\S)[^;&|()]*$"
)
# What a path argument must point at: a file, a folder, or either.
PathKind = Literal["file", "folder", "file or folder"]
# The search for a file a wrong path meant gives up after this many files.
_SEARCH_LIMIT = 20000


class ToolError(Exception):
    """A tool failed in a way the model should hear about and can recover from."""


class StoppedError(ToolError):
    """A command was stopped. What it printed until then is not in the message:
    only BashTool gives it to the model."""

    def __init__(self, why: str, stdout: str, stderr: str, left_out: int) -> None:
        super().__init__(
            f"command {why}, and was stopped along with everything it started"
        )
        self.why, self.stdout, self.stderr = why, stdout, stderr
        self.left_out = left_out


class OtherComputerError(ToolError, OSError):
    """A path on another computer that no call was allowed to use.

    An OSError too: what looks at a path before the user is asked passes over
    one, as over any path it cannot read.
    """


_WINDOWS = os.name == "nt"


def real_path(path: str, cwd: Path | None = None) -> str | None:
    """Where a path leads, or None if that is what it says: a link in a project
    can lead out of it, and git brings links along. Not looked for on another
    computer."""
    folder, path = str(cwd or Path.cwd()), os.path.expanduser(path)
    if computer_named(folder) or computer_named(path):
        return None
    try:
        given = os.path.join(os.path.realpath(folder), path)
        real = os.path.realpath(given)
    except (OSError, ValueError):
        return None
    says = os.path.normcase(os.path.normpath(given))
    return None if os.path.normcase(real) == says else real


def _shown_forms(name: str) -> set[str]:
    """A file's name, or a path, as the model gets it: from Hearth's tools with a
    \ufffd for each byte that is not UTF-8, and from bash with one for each letter
    that is cut off, which can be two or three bytes."""
    whole = os.fsencode(name).decode("utf-8", errors="replace")
    return {encode_text(name).decode(), whole}


def _shown_as(folder: Path, name: str) -> list[str]:
    """The names in a folder that the model is shown as this one, with a \ufffd
    in it. An empty list for a folder that is too big to be sure of or can't be
    listed."""
    if "\ufffd" not in name:
        return []
    try:
        with os.scandir(folder) as entries:
            names = [e.name for e in itertools.islice(entries, _SEARCH_LIMIT + 1)]
    except (OSError, ValueError):
        return []
    if len(names) > _SEARCH_LIMIT:
        return []
    return [found for found in names if name in _shown_forms(found)]


def as_named(path: str, cwd: Path | None = None) -> str:
    """A path with the real names of the files and folders in it (#422).

    A name can hold what UTF-8 has no bytes for, such as a byte of an old disk.
    The model is shown a \ufffd for it, and no file has the name it gives back.
    So where a name with one is not there, the only name in its folder that
    reads the same is used. For the working folder's own path that is the working
    folder, whatever is beside it. Any other path comes back as it was given, as
    does one on another computer, where a look would connect to it.
    """
    if "\ufffd" not in path or other_computer(path, cwd):
        return path
    named, corrected = cwd or Path(), False
    parts, own = Path(os.path.expanduser(path)).parts, named.parts
    if (
        cwd
        and len(parts) >= len(own)
        and all(
            shown in _shown_forms(part) for shown, part in zip(parts, own, strict=False)
        )
        and not os.path.lexists(Path(*parts[: len(own)]))
    ):
        parts, corrected = parts[len(own) :], True
    for part in parts:
        if "\ufffd" in part and not os.path.lexists(named / part):
            found = _shown_as(named, part)
            if len(found) == 1:
                named, corrected = named / found[0], True
                continue
        named /= part
    if not corrected:
        return path
    if cwd and named.is_relative_to(cwd):
        inside = named.relative_to(cwd)
        # A folder can have the name ~, which at the start is the home folder.
        named = named if inside.as_posix().startswith("~") else inside
    return named.as_posix()


@dataclass
class ToolContext:
    cwd: Path
    memory_path: Path
    output_limit: int = 6000
    todos: list[dict[str, str]] = field(default_factory=list)
    http_transport: httpx.BaseTransport | None = None
    # Where reminders are kept; beside memory.md when not given.
    reminders_path: Path | None = None
    # The user is not in a chat in the terminal, which shows reminders itself:
    # they use VS Code, or hearth -p, which ends with its answer.
    no_terminal_chat: bool = False
    # The calls in the model's reply being run, by name and arguments, so that
    # remember does not point at a fact a forget beside it takes out (#219).
    reply_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    # The names the model has for long ids in MCP servers' results (#251).
    short_ids: ShortIds = field(default_factory=ShortIds)
    # The other computer whose files the call that is running was allowed to use.
    computer: str | None = None

    @property
    def reminders_file(self) -> Path:
        return self.reminders_path or self.memory_path.with_name(reminders.FILE_NAME)

    def resolve(self, path: str) -> Path:
        """The whole path. OtherComputerError for one on another computer, unless
        the call that is running was allowed to use it: resolving it connects to
        that computer, and paths are looked at before the user is asked and
        after a no."""
        computer = other_computer(path, self.cwd)
        if computer and computer != self.computer:
            raise OtherComputerError(f"{path} is on another computer, {computer}")
        candidate = Path(os.path.expanduser(path))
        if not candidate.is_absolute():
            candidate = self.cwd / candidate
        return candidate.resolve()

    def from_bash(self, path: str, new: bool = False) -> str:
        """A path as Windows names it, where bash printed it under its own name.

        C:/Users is /c/Users in Git Bash and /mnt/c/Users in WSL, and each has
        a /tmp of its own. Windows reads /c/Users as C:/c/Users, so edit_file
        took a note's exact path for a made-up one and changed the project's
        file of that name, and write_file made the folders (#356). Any other
        path comes back as it was given, as every path does outside Windows.

        A file that is only where Windows reads the path, such as a real
        C:/tmp/x.py, is the one meant, unless the path may be for a new file.
        """
        if os.name != "nt" or path[:1] != "/":
            return path
        if path[1:2] in ("/", "\\") or computer_named(path):
            return path  # Windows' own, as //HOST/share is
        named = posixpath.normpath(path)  # /tmp//x.py is /tmp/x.py
        if drive := _BASH_DRIVE.match(named):
            top = f"{drive[1].upper()}:/"
            meant = Path(top + named[drive.end() :])
            known = os.path.isdir(top)
        else:
            own = bash_folder()
            if own is None or not f"{named}/".startswith(own[0]):
                return path
            name, folder = own
            inside = named[len(name) :]
            # Joined as text: Path(folder, "\\\\HOST\\x") is \\HOST\x.
            meant = Path(f"{folder}/{inside}")
            # In WSL's / the first folder has to be there: /testbed is made up.
            # It may be a link, as /lib is, which Windows does not follow.
            first = inside.split("/")[0]
            known = name != "/" or (
                first != "" and os.path.lexists(f"{folder}/{first}")
            )
        if not known:
            return path
        if not (new or os.path.exists(meant)) and os.path.exists(self.resolve(path)):
            return path
        return meant.as_posix()

    def names_in(self, searched: Path) -> Callable[[Path], str]:
        """What a search of a folder calls the files in it, for the model to open.

        That is the path from the working directory for a search of it or below
        it, and the whole path for a search elsewhere, so that a name opens as
        it is given. The path inside the folder searched reads as one in the
        working directory: shown todo.md from a folder of notes elsewhere,
        Qwen3.5-4B-NPU opened todo.md in the working directory until it was
        stopped (#353). Below the working directory repair mostly found the
        file meant, but not one whose name the working directory has too, nor
        among more than _SEARCH_LIMIT files, nor in a folder it skips, such as
        .venv (#355).
        """
        # Resolved, as searched is: `cd` through a link leaves cwd as it was given.
        cwd = self.cwd.resolve()
        if searched.is_relative_to(cwd):
            return lambda file: file.relative_to(cwd).as_posix()
        return lambda file: file.as_posix()

    def in_another_folder(self, path: str | Path) -> bool:
        """Whether a path that does not exist leads into another real folder.

        The folder is the path itself, where a file was wanted, or the nearest
        one above it that exists: with notes/list/todo.md for
        notes/lists/todo.md, notes is meant all the same. One that holds the
        working directory does not count, as the path has more likely lost a
        folder on the way. Nor does one at the root, such as /home, unless the
        path is directly in it: made-up paths begin with those.
        """
        given = Path(os.path.expanduser(path))
        named = self.cwd / given
        if ".." in named.parts:
            # Outside Windows, made-up/../notes is no folder, though notes is.
            named = self.resolve(str(given.parent)) / named.name
        above = (named, *named.parents)
        folder = next((p for p in above if os.path.isdir(p)), None)
        if folder is None or (folder not in above[:2] and len(folder.parts) <= 2):
            return False
        folder = folder.resolve()
        # Both forms: `cd` through a link leaves cwd as it was given.
        return not any(
            folder.is_relative_to(cwd) or cwd.is_relative_to(folder)
            for cwd in (self.cwd, self.cwd.resolve())
        )

    def missing(self, what: str, path: Path) -> ToolError:
        """The error for a path that does not exist.

        Small models often make up an absolute path from the working directory
        (dropping a folder, or inventing one), so a missing path outside it
        gets a pointer back, and to a file of the same name if there is one,
        unless the path leads into another folder that exists (#354). When
        several files in the project have that name, they are listed.
        """
        message = f"no such {what}: {path}"
        for part in (path, *path.parents):
            if part == self.cwd:  # which folder that is, is known
                break
            if len(same := _shown_as(part.parent, part.name)) > 1:
                return ToolError(
                    f"{message}. {len(same)} names in {part.parent} look the same to "
                    f"you, as {part.name}, so it is not clear which one is meant. "
                    "Tell the user so, who can rename them"
                )
        if not path.is_relative_to(self.cwd):
            message += (
                f". The working directory is {self.cwd}; give paths relative to it"
            )
            if (self.cwd / path.name).exists() and not self.in_another_folder(path):
                message += f", such as {path.name}"
        elif what != "folder":
            found = self.candidates(str(path.relative_to(self.cwd)), "file")
            if len(found) > 1:
                names = ", ".join(p.relative_to(self.cwd).as_posix() for p in found[:5])
                message += f". Files with that name: {names}"
        return ToolError(message)

    def candidates(self, path: str, kind: PathKind) -> list[Path]:
        """What a path that does not exist most likely meant, inside the project.

        Small models add a leading slash to a relative path, piece together an
        absolute path that drops or invents a folder, or give only a file's
        name. A file is looked for by name; one result means the answer is
        clear, several that it is not. A folder is the longest tail of the
        path that exists under the working directory.
        """
        given = Path(os.path.expanduser(path))
        parts = [p for p in given.parts if p not in (given.anchor, ".", "..")]
        if kind != "folder" and (files := self._files_like(parts)):
            return files
        # A folder, or a file the search could not reach (a huge project, a
        # folder the search skips).
        for size in range(len(parts), 0, -1):
            candidate = self.cwd.joinpath(*parts[-size:])
            if _is_kind(candidate, kind):
                return [candidate]
        return []

    def _files_like(self, parts: Sequence[str]) -> list[Path]:
        """Files with the path's name whose folders match the most of the path.

        `/made/up/app/mod.py` is `pkg/app/mod.py` before it is `mod.py`. Among
        equals, the file that the end of the path names in full from the
        working directory wins: `/made/up/mod.py` is `mod.py`, not
        `pkg/mod.py`. Empty when the project is too big to be sure.

        Qwen3.5 sometimes stops a name at the dot (`calc.` for `calc.py`), so
        a name that ends with a dot stands for the files that begin with it.
        """
        if not parts:
            return []
        name = parts[-1]
        cut_short = name.endswith(".")
        best: list[Path] = []
        score = 0
        for seen, file in enumerate(_walk_files(self.cwd)):
            if seen >= _SEARCH_LIMIT:
                return []
            if file.name != name and not (cut_short and file.name.startswith(name)):
                continue
            folders = file.relative_to(self.cwd).parts[:-1]
            shared = 1 + _shared_tail(folders, parts[:-1])
            if shared > score:
                best, score = [file], shared
            elif shared == score:
                best.append(file)
        folder = self.cwd.joinpath(*parts[len(parts) - score : -1])
        return [f for f in best if f.parent == folder] or best


# The strings a boolean argument can be given as that mean true.
_TRUE_WORDS = frozenset({"true", "1", "yes", "on"})


class Tool(ABC):
    # Class attributes for Hearth's own tools; a tool from an MCP server sets
    # them per instance.
    name: str
    description: str
    parameters: dict[str, Any]
    default_kind: ClassVar[Kind] = "read"
    # What the `path` argument must point at, for tools that need it to exist.
    path_kind: ClassVar[PathKind | None] = None
    # True when the output shows how things are now (a file's contents, a
    # search), so an older result of the same call is out of date.
    shows_state: ClassVar[bool] = False
    # True when a result holds text someone else wrote, such as a web page or
    # an email: the agent marks it as not the user's instructions (#258).
    # An MCP tool sets it per instance, from its entry's from_others.
    outside_text: bool = False
    # True for a tool that asks before every call, in auto mode too, and that
    # an "always" answer does not cover (MCP's always_ask).
    always_ask: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def kind(self, args: dict[str, Any]) -> Kind:
        return self.default_kind

    def asks_always(self, args: dict[str, Any], cwd: Path | None = None) -> bool:
        """Whether this call asks in every mode, with no "always" to answer."""
        return self.always_ask

    def asks_after_outside_text(self, args: dict[str, Any]) -> bool:
        """Whether this call asks as asks_always does once text someone else
        wrote is in the conversation (#339). None of Hearth's own tools do:
        a web page would make coding in auto mode ask after every fetch."""
        return False

    def computer(self, args: dict[str, Any], cwd: Path | None = None) -> str | None:
        """The other computer whose files this call names, or None."""
        path = args.get("path")
        if "path" not in self.parameters.get("properties", {}):
            return None
        return other_computer(path, cwd) if isinstance(path, str) else None

    def starts(self, args: dict[str, Any], cwd: Path | None = None) -> str | None:
        """What a call that only reads would start here all the same, or None."""
        return None

    @property
    def identity(self) -> str:
        """What an "always" answer is kept under."""
        return self.name

    def always_covers(
        self, args: dict[str, Any], cwd: Path | None = None
    ) -> str | None:
        """What an "always" answer to this call covers when that is less than
        the whole tool, in words for the prompt. None for the whole tool."""
        computer = self.computer(args, cwd)
        return f"files on {computer}" if computer else None

    def summary(self, args: dict[str, Any]) -> str:
        """One line for the terminal: what this call is about to do."""
        first = next(iter(self.parameters.get("required", [])), None)
        return str(args.get(first, "")) if first else ""

    def blocked_reason(self, args: dict[str, Any]) -> str | None:
        return None

    def found_nothing(self, args: dict[str, Any], result: str) -> bool:
        """True when this call was a search and its result says it found nothing."""
        return False

    def confirm_note(self, args: dict[str, Any], cwd: Path | None = None) -> str:
        """A line for the permission prompt: what this call sends, and where."""
        if computer := self.computer(args, cwd):
            return (
                f"This may use files on another computer, {computer}. Windows "
                "would connect to it, and may sign in there as you."
            )
        path = args.get("path")
        if self.kind(args) == "write" and isinstance(path, str) and path:
            if real := real_path(path, cwd):
                return f"Through a link or a short name, this is {real}"
        return ""

    def check_args(self, args: dict[str, Any], ctx: ToolContext | None = None) -> None:
        """Raise ToolError for a call that cannot be run as it is."""
        missing = [k for k in self.parameters.get("required", []) if k not in args]
        if missing:
            raise ToolError(f"missing required argument(s): {', '.join(missing)}")
        if ctx and self.kind(args) == "write":
            _refuse_other_than_text(args, self.parameters)
            _refuse_document(str(args.get("path") or "."), ctx)
            _refuse_colon(str(args.get("path") or "."), new=self.path_kind is None)
            _refuse_special(str(args.get("path") or "."), ctx)

    def adapt(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """Rename arguments a model gives under other names this tool can read.

        Returns the arguments to use and a note for the model, empty when
        nothing was changed. Runs before ``fits``, so that a made-up tool name
        with such arguments can still stand in for this tool. Every tool reads
        a model's usual names for its parameters (file_path for path), as an
        XML-style call is read (PARAMETER_ALIASES).
        """
        known = self.parameters.get("properties", {})
        pairs, renamed = rename_aliases(list(args.items()), known)
        return (dict(pairs), alias_note(self.name, renamed)) if renamed else (args, "")

    def fits(self, args: dict[str, Any]) -> bool:
        """True when args are a complete call of this tool and nothing else."""
        known = self.parameters.get("properties", {})
        required = self.parameters.get("required", [])
        return all(k in args for k in required) and all(k in known for k in args)

    def coerce(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """Turn a boolean argument given as a string into a boolean.

        Qwen3.5 sends `"ignore_case": "False"`, and as a non-empty string it
        would count as true: grep ignored case, and edit_file with
        `"replace_all": "false"` replaced every match (#62). "true", "1",
        "yes" and "on" are true, whatever their case; any other string is
        false. Returns the arguments to use and a note for the model, empty
        when nothing was changed.
        """
        known = self.parameters.get("properties", {})
        fixed, notes = dict(args), []
        for key, value in args.items():
            if isinstance(value, str) and known.get(key, {}).get("type") == "boolean":
                fixed[key] = value.strip().lower() in _TRUE_WORDS
                notes.append(
                    f"({key} takes true or false, not a string; "
                    f"read {json.dumps(value)} as {json.dumps(fixed[key])}.)"
                )
        return (fixed, "\n".join(notes)) if notes else (args, "")

    def repair(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[dict[str, Any], str]:
        """Correct a path that does not exist when it is clear what was meant.

        Returns the arguments to use and a note for the model, empty when
        nothing was changed. This runs before the permission check, so the
        user is asked about the file that will really be touched.

        A path into another folder that exists is left alone: asked to change
        notes/todo.md, which was in notes/lists, edit_file changed the
        project's todo.md (#354). Unless all its folders are the file's own,
        with a slash too many: on Linux /lib/x.js can mean lib/x.js or
        web/lib/x.js, though /lib exists.

        A path bash printed is read as the file it names (#356), and a name
        with a \ufffd as the one it was shown for (#422). It is the same file, so
        the model is not told; the user is shown the new path.
        """
        given = args.get("path")
        if self.path_kind is None or not isinstance(given, str) or not given:
            return args, ""
        meant = as_named(ctx.from_bash(given), ctx.cwd)
        if meant != given:
            args = {**args, "path": meant}
        if _is_kind(ctx.resolve(meant), self.path_kind):
            return args, ""
        # From the path as given: /c/x.py can be the project's c/x.py.
        found = ctx.candidates(given, self.path_kind)
        if len(found) != 1:
            return args, ""
        inside = found[0].relative_to(ctx.cwd)
        path = Path(given)
        folders = path.parts[1:-1]
        extra_slash = (
            path.root
            and not path.drive
            and _shared_tail(inside.parts[:-1], folders) == len(folders)
        )
        if not extra_slash and ctx.in_another_folder(meant):
            return args, ""
        relative = inside.as_posix() or "."
        note = f"(There is no {self.path_kind} at {given}; used {relative} instead.)"
        return {**args, "path": relative}, note

    @abstractmethod
    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Do it, and return the text the model gets."""


# The tool a made-up name most likely meant, by its first word: Qwen3.5 asks
# for read_function, read_project and read_def when it wants read_file.
_TOOL_BY_VERB = {
    **dict.fromkeys(["read", "view", "open", "cat", "show"], "read_file"),
    **dict.fromkeys(["list", "find", "ls", "glob"], "glob"),
    **dict.fromkeys(["search", "grep", "rg"], "grep"),
    **dict.fromkeys(
        [
            "run",
            "exec",
            "execute",
            "shell",
            "terminal",
            "command",
            "python",
            "python3",
            "sh",
            "node",
        ],
        "bash",
    ),  # fmt: skip
    **dict.fromkeys(["write", "create", "save"], "write_file"),
    **dict.fromkeys(["edit", "replace", "modify", "patch"], "edit_file"),
    **dict.fromkeys(["fetch", "browse", "http", "download"], "web_fetch"),
    **dict.fromkeys(["google", "bing", "websearch", "duckduckgo"], "web_search"),
}
# What a made-up search_ name searches when it is not the local files (#163):
# search_web and search_internet want web_search, search_code wants grep.
_WEB_WORDS = frozenset({"web", "internet", "online", "google", "bing", "www"})


def tool_for_verb(name: str, available: Iterable[str]) -> str | None:
    """The tool an unknown name asks for by its first word (read_function).

    A namespace before the name is left out: gpt-oss calls container.exec,
    container.write_file and repo_browser.open_file (#172). What is left may
    be a tool's own name.
    """
    available = list(available)
    name = name.rpartition(".")[2]
    if name in available:
        return name
    words = re.split(r"[_\W]", name.lower())
    # Qwen3.5-4B-NPU called file_write, and was asked whether it meant
    # todo_write (#175): a name that starts with "file" has its verb second.
    verb = words[1] if words[0] in ("file", "files") and len(words) > 1 else words[0]
    guess = _TOOL_BY_VERB.get(verb)
    if guess == "grep" and _WEB_WORDS.intersection(words[1:]):
        # Not grep, even without web_search: a query is not a pattern for
        # the local files.
        guess = "web_search"
    return guess if guess in available else None


def suggest_tool(name: str, available: Iterable[str]) -> str | None:
    """The tool a call to an unknown tool most likely meant, if any.

    A guess from the name's first word is sure enough to run in its place. A
    guess from the spelling alone is not: remove_file is closest to read_file.
    """
    available = list(available)
    if guess := tool_for_verb(name, available):
        return guess
    close = difflib.get_close_matches(name.lower(), available, n=1, cutoff=0.6)
    return close[0] if close else None


def _refuse_document(given: str, ctx: ToolContext) -> None:
    """Raise ToolError for a PDF or Office file, there or not, as one to write.

    read_file reads these formats (#165) and no tool writes them: write_file
    put bare text in place of a Word file and said "Replaced" (#385). Part of
    check_args, so the user is not asked to allow what cannot be done.
    """
    try:
        # Windows drops dots and spaces from the end of a name, so writing
        # "new.docx." makes new.docx. resolve keeps them on a file that is not
        # there yet, and abspath gives the name Windows will use.
        path = Path(os.path.abspath(ctx.resolve(given)))
        folder = path.is_dir()
    except OtherComputerError:  # not looked at before the user is asked
        path, folder = Path(os.path.abspath(given)), False
    except (OSError, ValueError):  # a broken path, for run to report
        return
    if is_document(path) and not folder:
        raise ToolError(
            f"Hearth can read {path.suffix.lower()} files but not write them, so "
            f"nothing was written to {path.name}. Tell the user so; to save text, "
            "write a .md, .txt or .csv file"
        )


def _refuse_colon(given: str, new: bool) -> None:
    """Raise ToolError for a path to write with a colon in a name, on Windows.

    There the text goes into a hidden stream of the file named before the
    colon: write_file to "Recipe: Lentil soup.md" said "Created", and the user
    had an empty file named Recipe (#387). new: the file may be a new one, so
    another name for it is a help.
    """
    if os.name != "nt" or (other := _without_colons(given)) == given:
        return
    # Only another name in the same folder: for /C:/Users/me/a.md it would be
    # /C-/Users/me/a.md, in a new folder that nobody meant.
    folder = re.sub(r"[^\\/]*\Z", "", given)
    same = new and other.startswith(folder)
    hint = f". Use another name, such as {other}" if same else ""
    raise ToolError(
        "a file name on Windows can't have a colon, so nothing was written to "
        f"{given}{hint}"
    )


def _refuse_special(given: str, ctx: ToolContext) -> None:
    """Raise ToolError for a pipe, a socket or a device as the file to write.

    Opening a named pipe waits for a program at its other end (#461).
    """
    try:
        path = ctx.resolve(given)
        mode = path.stat().st_mode
    except (OSError, ValueError):  # a new file, or a broken path, for run to report
        return
    if not stat.S_ISREG(mode) and not stat.S_ISDIR(mode):
        raise ToolError(
            f"{path} is not a regular file, but a pipe, a socket or a device, so "
            "nothing was written"
        )


def _without_colons(given: str) -> str:
    """A Windows path with no colon after its drive: "Plan - May.md" for
    "Plan: May.md". The same path, when it has none there."""
    drive, rest = ntpath.splitdrive(given)
    if re.fullmatch(r"[^A-Za-z]:", drive):
        drive, rest = "", given  # "9:30 meeting.md": no drive is called 9:
    return drive + re.sub(r" *: +", " - ", rest).replace(":", "-")


# What a value that is not text is called, for the model that sent it.
_NOT_TEXT = {
    dict: "an object",
    list: "a list",
    bool: "true or false",
    float: "a number",
    type(None): "null",
}


def _refuse_other_than_text(args: dict[str, Any], parameters: dict[str, Any]) -> None:
    """Raise ToolError for a value to write that is not the text itself.

    str() writes an object, true and null as Python has them: a file held
    {'debug': True} (#387). Nor is a number with a point always what the model
    wrote: 3.10 is read as 3.1. A whole number is, so 8080 is taken as text.
    """
    for key in parameters.get("required", []):
        value = args[key]
        if parameters["properties"][key].get("type") != "string" or (
            isinstance(value, (str, int)) and not isinstance(value, bool)
        ):
            continue
        text = "the file's text" if key == "content" else "text"
        raise ToolError(
            f"{key} must be {text} as one string, not "
            f"{_NOT_TEXT.get(type(value), 'another value')}, so nothing was written"
        )


def _is_kind(path: Path, kind: PathKind) -> bool:
    if kind == "file":
        return path.is_file()
    return path.is_dir() if kind == "folder" else path.exists()


def _shared_tail(one: Sequence[str], other: Sequence[str]) -> int:
    """How many trailing parts two paths have in common."""
    count = 0
    for a, b in zip(reversed(one), reversed(other), strict=False):
        if a != b:
            break
        count += 1
    return count


def _obj(required: list[str], **props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required}


def _str(description: str) -> dict[str, Any]:
    return {"type": "string", "description": description}


def _int(description: str) -> dict[str, Any]:
    return {"type": "integer", "description": description}


def truncate(text: str, limit: int, left_out: int = 0) -> str:
    """Keep the head and tail of long output, where the useful parts usually are.
    left_out: how many characters its middle has lost already."""
    if len(text) <= limit:
        # Only blank lines came after what was left out.
        note = f"\n... [{left_out} characters omitted] ..." if left_out else ""
        return text + note
    head = limit * 2 // 3
    tail = limit - head
    omitted = left_out + len(text) - head - tail
    return f"{text[:head]}\n... [{omitted} characters omitted] ...\n{text[-tail:]}"


# ---------------------------------------------------------------------------
# Shell
# ---------------------------------------------------------------------------


# On Windows, `bash` is often WSL's bash.exe (in WindowsApps, or System32 on
# older systems). It hands its arguments to a shell of its own first, which
# expands $ variables before bash sees the script: exit codes were lost, `cd`
# did not carry over, and a model's `for f in *.py; do ... $f` got nothing.
# `wsl.exe --exec` starts bash without that shell, so the script arrives as
# written. Git Bash, and bash on Linux or in WSL itself, need none of this.
_WSL_LAUNCHER_FOLDERS = {"windowsapps", "system32"}
# Git Bash changes a script that Windows hands it as an argument: two backslashes
# in a row arrive as one, and what comes after about 8,190 characters is dropped,
# with exit code 0 (#409). A variable arrives as it is. The programs that the
# script starts do not get it, and without it bash fails instead of doing nothing.
_SCRIPT = "HEARTH_BASH_SCRIPT"
_RUN_SCRIPT = f'export -n {_SCRIPT}; eval "${{{_SCRIPT}?}}"'
# Before a command with a letter outside ASCII, which arrives in UTF-8. The locale
# of WSL or of Linux can have another charset, such as GBK or Shift JIS, in which
# the last byte of a letter and the character after it are one. Then bash goes on
# in UTF-8, or byte by byte where it has no such locale. In UTF-8 the letter here is
# one character, and in a charset of single bytes, which joins nothing, it is three.
_READ_AS_UTF8 = (
    "__gf_c=\u4e2d\n"
    "case ${#__gf_c} in 1|3) ;; *) { export LC_ALL=C.UTF-8; } 2>/dev/null\n"
    "case ${#__gf_c} in 1) ;; *) export LC_ALL=C;; esac;; esac\n"
)


@dataclass(frozen=True)
class BashLauncher:
    argv: tuple[str, ...]  # start() adds the script
    wsl: bool = False
    git_bash: bool = False
    # Shell code that prints the folder as a path Hearth can start in next.
    # On Windows, $PWD is /mnt/c/... in WSL and /c/... in Git Bash.
    pwd: str = '"$PWD"'
    # Shell code that prints, on Windows, where the folder is that only this
    # bash knows by its name: /tmp in Git Bash, and all of / in WSL.
    own_folder: tuple[str, str] | None = None

    def start(self, script: str) -> tuple[list[str], dict[str, str]]:
        """The arguments that run a script in bash, and the variables they need."""
        if self.git_bash:
            return [*self.argv, "-c", _RUN_SCRIPT], {_SCRIPT: script, **_in_utf8()}
        return [*self.argv, "-c", script], {}


def _in_utf8() -> dict[str, str]:
    """The variable that sets the charset for Git Bash, changed to UTF-8.

    The script arrives in UTF-8. With LANG=en_US, Git Bash took it for ISO-8859-1
    and found no file Café.txt.
    """
    for name in ("LC_ALL", "LC_CTYPE", "LANG"):  # the first that is set counts
        value = os.environ.get(name)
        if value in ("C", "POSIX"):  # Git Bash's file names are in UTF-8 with these
            return {}
        if value:
            return {name: re.sub(r"(\.[^@]*)?(?=@|$)", ".UTF-8", value, count=1)}
    return {}


def find_bash(
    which: Callable[[str], str | None] = shutil.which, windows: bool | None = None
) -> BashLauncher:
    """How to start bash for the bash tool."""
    windows = os.name == "nt" if windows is None else windows
    found = which("bash")
    if not windows or found is None:
        return BashLauncher(("bash",))
    # PureWindowsPath: found is a Windows path, and the tests run on Linux too.
    if PureWindowsPath(found).parent.name.lower() in _WSL_LAUNCHER_FOLDERS:
        wsl = which("wsl") or "wsl.exe"
        return BashLauncher(
            (wsl, "--exec", "bash"),
            wsl=True,
            pwd='"$(wslpath -w "$PWD")"',
            own_folder=("/", "wslpath -w /"),
        )
    return BashLauncher(
        (found,),
        git_bash=True,
        pwd='"$(cygpath -w "$PWD")"',
        own_folder=("/tmp/", "cygpath -w /tmp"),
    )


@functools.cache
def bash_launcher() -> BashLauncher:
    return find_bash()


@functools.cache
def bash_folder() -> tuple[str, str] | None:
    """The launcher's own_folder, and where bash says it is on Windows.

    None when there is none, or bash could not say.
    """
    launcher = bash_launcher()
    if launcher.own_folder is None:
        return None
    name, script = launcher.own_folder
    try:
        status, out, *_ = run_shell([*launcher.argv, "-c", script], Path.home(), 30)
    except (OSError, ToolError):
        return None
    folder = out.strip()
    return (name, folder) if status == 0 and folder else None


# How bash names a drive on Windows: /c/Users in Git Bash, /mnt/c/Users in WSL.
# Not the drive alone: /c is more likely the project's folder c, and a search
# of all of C: would take minutes.
_BASH_DRIVE = re.compile(r"/(?:mnt/)?([A-Za-z])/(?=[^/])")


# Small models type python or python3 as if both always existed. On Windows,
# `bash` is often WSL's, where only python3 exists, or Git Bash, where python3
# can be the Microsoft Store stub; on Linux, python may be missing.
# -I: without it, Python imports modules from the folder it runs in, some of its
# own that it needs only later among them.
_PYTHON_CHECK = "-I -c 'import sys; assert sys.version_info[0] == 3' >/dev/null 2>&1"
# "probed" at the end shows the script ran: a bash that cannot start, such as
# WSL's bash.exe with no distribution installed, says nothing about Python.
_PYTHON_PROBE = (
    f"python3 {_PYTHON_CHECK} && echo python3; python {_PYTHON_CHECK} && echo python"
    "; echo probed"
)
# A shell command that searches, for counting searches that found nothing.
_SEARCH_COMMAND = re.compile(r"\b(grep|egrep|rg|ag|ack|find|fd)\b")
# Options and redirections after which a command prints nothing when it works.
_SILENT_ON_SUCCESS = re.compile(
    r"(?<!\S)(-[A-Za-z]*q[A-Za-z]*|--quiet|--silent|-delete|-exec\w*|-ok\w*)(?!\S)"
    r"|(?<!2)>"  # 2>/dev/null only hides errors
)
_PYTHON_MISSING = re.compile(
    r"\b(python3?): (?:command )?not found|^(Python) was not found", re.MULTILINE
)


@functools.cache
def bash_pythons() -> tuple[str, ...] | None:
    """The commands that run Python 3 in the bash tool's shell, python3 first.

    None when that could not be found out (no bash, or it hung).
    """
    try:
        proc = subprocess.run(
            [*bash_launcher().argv, "-c", _PYTHON_PROBE],
            cwd=Path.home(),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    words = proc.stdout.split()
    if "probed" not in words:
        return None
    return tuple(w for w in words if w in ("python3", "python"))


def python_hint(output: str, pythons: tuple[str, ...] | None) -> str:
    """A note for a command that failed because its Python command is missing."""
    match = _PYTHON_MISSING.search(output)
    if not match or not pythons:
        return ""
    if match.group(1):
        missing = match.group(1)
    elif len(pythons) == 1:
        # The Store stub's message does not say which name was typed; when
        # only one name works, the other one was.
        missing = "python3" if pythons[0] == "python" else "python"
    else:
        return ""
    working = next((p for p in pythons if p != missing), None)
    if missing in pythons or working is None:
        return ""
    return f"[{missing} is not installed in this shell; run Python as {working}]"


# Qwen3.5 starts commands with cd to folders that do not exist (/w, /d/work,
# /testbed) and repeats them after the error, a whole run's steps at times
# (#73). The shell already starts in the working directory.
# Up to the message's own ending, so that a drive (C:/work) is part of the
# folder.
_NO_SUCH_FOLDER = re.compile(r"\bcd: ([^\n]+?): No such file or directory")


def cd_hint(output: str, cwd: Path) -> str:
    """A note for a command whose cd named a folder that does not exist."""
    match = _NO_SUCH_FOLDER.search(output)
    if not match:
        return ""
    return (
        f"[There is no folder {match[1]}. This shell is already in {cwd}, the "
        "working directory: run the command without the cd.]"
    )


def _starts_an_argument(command: str, at: int) -> bool:
    """Whether a whole argument of the command starts at `at`.

    A pattern sees only the characters next to a word, so `README.` in
    `git commit -m "Update the README. Fix typos"` looked like an argument and
    was completed to README.md (#79). shlex reads the quotes: before a word
    inside a quoted string a quote is still open, and after an escaped space
    (`a\\ README.`) the word goes on instead of a new one starting.
    """
    before = command[:at]
    try:
        return len(shlex.split(before + "x")) > len(shlex.split(before))
    except ValueError:  # a quote still open: `at` is inside a quoted string
        return False


# A heredoc's opening: `<<EOF`, `<<-EOF`, `<< 'EOF'`, `<<"EOF"` or `<<\EOF`.
_HEREDOC = re.compile(
    r"<<(-?)[ \t]*(?:'([^'\n]*)'|\"([^\"\n]*)\"|\\?([^\s;|&<>()'\"]+))"
)
# A here-string and its word, when the word has no quotes: `<<< README.`.
_HERE_STRING = re.compile(r"<<<[ \t]*[^\s;|&()'\"]*")


def _without_text(command: str) -> str:
    """The command with its comments and heredoc text blanked out.

    A word there is text, not an argument: `See the README.` in a heredoc was
    completed to README.md and written to the file so, and a `# comment` got
    the same (#157). Each character of such text becomes a space, so places
    in the result are places in the command. Line breaks stay.
    """
    out = list(command)
    waiting: list[tuple[str, bool]] = []  # heredocs opened on this line
    quote = ""
    at, end = 0, len(command)

    def blank(start: int, stop: int) -> None:
        for i in range(start, stop):
            if out[i] not in "\r\n":
                out[i] = " "

    while at < end:
        char = command[at]
        if char == "\n" and waiting:  # quoted or not, the texts start here
            for word, tabs in waiting:
                stop = _heredoc_end(command, at + 1, word, tabs)
                blank(at + 1, stop)
                at = min(stop, end - 1)
            waiting = []
        elif quote:
            if char == "\\" and quote == '"':
                at += 1
            elif char == quote:
                quote = ""
        elif char == "\\":
            at += 1
        elif char in "'\"":
            quote = char
        elif char == "#" and (at == 0 or command[at - 1] in " \t\n;&|("):
            stop = command.find("\n", at)
            stop = end if stop < 0 else stop
            blank(at, stop)
            at = stop - 1
        elif here_string := _HERE_STRING.match(command, at):
            blank(at + 3, here_string.end())
            at += 2  # a quoted word is read on from here
        elif heredoc := _HEREDOC.match(command, at):
            waiting.append(
                (heredoc[2] or heredoc[3] or heredoc[4] or "", bool(heredoc[1]))
            )
            at = heredoc.end() - 1
        at += 1
    return "".join(out)


def _heredoc_end(command: str, start: int, word: str, tabs: bool) -> int:
    """Where a heredoc's text ends: after its closing line, or with the command."""
    at = start
    while at < len(command):
        stop = command.find("\n", at)
        stop = len(command) if stop < 0 else stop
        line = command[at:stop].rstrip("\r")
        if (line.lstrip("\t") if tabs else line) == word:
            return stop
        at = stop + 1
    return len(command)


class BashTool(Tool):
    name = "bash"
    description = (
        "Run a bash command and return its output. The working directory "
        "persists between calls, so `cd` works. Send a background job's "
        "output to a file: `cmd > log 2>&1 &`."
    )
    parameters = _obj(
        ["command"],
        command=_str("The command to run"),
        timeout=_int("Seconds before the command is stopped (default 120)"),
    )
    default_kind = "exec"

    def kind(self, args: dict[str, Any]) -> Kind:
        return "read" if is_read_only_command(str(args.get("command", ""))) else "exec"

    def computer(self, args: dict[str, Any], cwd: Path | None = None) -> str | None:
        """The first other computer named in the command's words, once unquoted.

        Not for a command that chains, pipes or redirects, unless it only reads:
        it is asked about each time, and can hold a file's text, where `n // 2`
        names nothing.
        """
        if not _WINDOWS:
            return None
        # Read as is_read_only_command reads it, so that no word is lost here.
        command = _HARMLESS_REDIRECT.sub(" ", str(args.get("command", "")))
        reads = self.kind(args) == "read"
        if reads:
            if bash_launcher().wsl:
                return None  # //HOST/share is a folder of Linux to its programs
        elif COMPOUND.search(command):
            return None
        for segment in _simple_commands(command):
            try:
                words = shlex.split(segment)
                filled_in = shlex.split(mark_wildcards(segment))
            except ValueError:
                continue  # not read-only, and no "always" covers it
            colons, sed, curl = _paths_after_a_colon(words), False, False
            for at, (word, colon) in enumerate(zip(words, colons, strict=True)):
                # Listing // alone goes through the computers of the network.
                if word.replace("\\", "/") == "//" and not _is_searched_for(words, at):
                    return word
                if found := _computer_in_word(word, colon, cwd):
                    return found
                if not reads and (found := _computer_in_address(word, cwd)):
                    return found
                if sed and (found := _computer_in_sed(word, cwd)):
                    return found
                if curl and _curl_may_open_a_file(word):
                    return word
                sed = sed or _SED.fullmatch(word) is not None
                curl = curl or (not reads and _CURL.fullmatch(word) is not None)
            if name := _list_among_files(filled_in, cwd):
                return f"one that {name} may name"
        return None

    def starts(self, args: dict[str, Any], cwd: Path | None = None) -> str | None:
        """The settings of the project that make a git command which only reads
        start a program or fetch, as `diff.external=sh x.sh`, or what it would
        open on another computer."""
        cwd, commands = cwd or Path.cwd(), self._reads_git(args)
        # `git branch -v` reads commits, which a partial clone may have to fetch.
        if commands & (READ_ONLY_GIT | {"branch"}):
            return git_starts(cwd, not commands.isdisjoint(("status", "diff")))
        # `git remote` only reads the settings.
        elsewhere = _git_elsewhere("", cwd) if commands else None
        return _printable(elsewhere) if elsewhere else None

    def _reads_git(self, args: dict[str, Any]) -> set[str]:
        """The git commands, such as status, in a command that only reads."""
        if self.kind(args) != "read":
            return set()
        # Read as is_read_only_command reads it, so that it can be split.
        command = _HARMLESS_REDIRECT.sub(" ", str(args.get("command", "")))
        simple = map(shlex.split, _simple_commands(command))
        return {words[1] for words in simple if words[:1] == ["git"] and words[1:]}

    def confirm_note(self, args: dict[str, Any], cwd: Path | None = None) -> str:
        if settings := self.starts(args, cwd):
            return (
                "This only reads, but the git settings of this project may make it "
                f"start a program or fetch: {truncate(settings, 300)}"
            )
        return super().confirm_note(args, cwd)

    def always_covers(
        self, args: dict[str, Any], cwd: Path | None = None
    ) -> str | None:
        return None  # PermissionPolicy._key says it for commands

    # gpt-oss runs a command through its container.exec as a program's
    # arguments: {"cmd": ["bash", "-lc", "sed -n '1,200p' a.py"]} (#172).
    _SHELLS = {"bash", "sh", "zsh", "/bin/bash", "/bin/sh", "/usr/bin/bash"}
    _SHELL_FLAGS = {"-c", "-lc", "-cl", "-ic"}

    def adapt(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """Read cmd as command: a string as it is, a list as the command it runs.

        Before the permission check, so that it sees the command that runs.
        Left as it is when command is also given, or cmd is neither.
        """
        args, renamed = super().adapt(args)
        cmd = args.get("cmd")
        if "command" in args or "cmd" not in args:
            return args, renamed
        if isinstance(cmd, str):
            command = cmd
        elif isinstance(cmd, list) and cmd and all(isinstance(a, str) for a in cmd):
            shell_line = (
                len(cmd) == 3 and cmd[0] in self._SHELLS and cmd[1] in self._SHELL_FLAGS
            )
            command = cmd[2] if shell_line else shlex.join(cmd)
        else:
            return args, renamed
        adapted = {k: v for k, v in args.items() if k != "cmd"}
        adapted["command"] = command
        note = "(bash takes the command as a string in command, not cmd.)"
        return adapted, "\n".join(n for n in (renamed, note) if n)

    def repair(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[dict[str, Any], str]:
        """Complete a file name the model stopped at the dot.

        Qwen3.5 wrote `sed -i 's/X = 10/X = 5/' inventory.` for inventory.py
        (#58), as it does in the file tools' paths. An argument that ends in
        a dot and names no file gets the rest of the one file whose name
        begins with it, in the folder the argument points to.
        """
        command = args.get("command")
        if not isinstance(command, str):
            return args, ""
        done: list[str] = []
        # What comes before a name is read without comments and heredoc text,
        # so that a quote mark or a `cd` there says nothing about the name.
        code = _without_text(command)

        def complete(match: re.Match[str]) -> str:
            if code[match.start() : match.end()] != match[0]:
                return match[0]  # a word of a comment or a heredoc's text (#157)
            if not _starts_an_argument(code, match.start()):
                return match[0]  # a word in a quoted message, not a name (#79)
            if _CHANGES_FOLDER.search(code, 0, match.start()):
                return match[0]  # not known which folder the name is in
            if _SEARCH_PROGRAM.search(code, 0, match.start()):
                return match[0]  # may be the pattern, not a file
            quote, word = match[1], match[2]
            folder, slash, name = word.rpartition("/")
            try:
                # `/inventory.` is in the root folder, not the working one.
                where = ctx.resolve(folder or slash) if slash else ctx.cwd
                if (where / name).exists():
                    return match[0]
                found = [n for n in os.listdir(where)
                         if n.startswith(name) and (where / n).is_file()]  # fmt: skip
            except (OSError, ValueError):
                return match[0]
            if len(found) != 1:
                return match[0]
            full = word + found[0][len(name) :]
            done.append(f"{word} as {full}")
            return f"{quote}{full}{quote}"

        fixed = _CUT_NAME.sub(complete, command)
        if not done:
            return args, ""
        return {**args, "command": fixed}, f"(Ran it with {', '.join(done)}.)"

    def found_nothing(self, args: dict[str, Any], result: str) -> bool:
        # grep exits with 1 when nothing matched. After `| head` it exits with
        # 0, so printing nothing counts too, unless the command prints nothing
        # when it works: grep -q, output sent to a file, find -delete.
        command = str(args.get("command", ""))
        if not _SEARCH_COMMAND.search(command):
            return False
        return result == "[exit code 1]" or (
            result == "(no output)" and not _SILENT_ON_SUCCESS.search(command)
        )

    def blocked_reason(self, args: dict[str, Any]) -> str | None:
        command = str(args.get("command", ""))
        script = f"{command}\n"  # as run() gives it to bash
        # Git Bash drops each \r, so there a \ before \r\n joins two lines too.
        unix = script.replace("\r", "")
        # The command is read three times: as written, with its quoting taken
        # off, and with its lines joined. The patterns expect a path as bash sees
        # it, so `of="/dev/sda"`, `> '/dev/sda'` and `of=/dev/"sda"` got past
        # them, and in auto mode nothing else stood in the way (#156). Taking the
        # quoting off is plain text removal, so unlike parsing the command it
        # cannot fail.
        bare = _QUOTING.sub("", command)
        texts = (command, bare, unix.replace("\\\n", ""))
        # An rm is looked for once more with the home folder's path as ~.
        scripts = {script, unix}
        home = _home_path()
        scripts |= {home.sub("~", text) for text in scripts}
        if any(p.search(text) for p in BLOCKED_COMMANDS for text in texts) or (
            (
                any(_removes_everything(text, home) for text in scripts)
                or _FORMATS_DISK.search(command)
                or _FORMATS_DISK.search(bare)
            )
            # Split in quotes too, as before #411, so that no more is let through.
            and not is_read_only_command(command, _SEGMENTS.split)
        ):
            return "this command could destroy the system and is never run"
        return None

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        command = str(args["command"])
        timeout = int(args.get("timeout") or 120)
        launcher = bash_launcher()
        # Made up for each run: a file that a command prints could hold a fixed
        # one, with a folder on another computer after it for Hearth to look at.
        marker = f"__HEARTH_CWD_{uuid.uuid4().hex}__"
        # With Python's own charset another one, bash gets the command in that.
        sent_as_utf8 = sys.getfilesystemencoding() == "utf-8"
        # In quotes, so that what it leaves open, such as a heredoc, ends with it and
        # takes in none of the lines after it (#498). The line break is for a \ at
        # its end, which would be a word of its own without one.
        quoted = shlex.quote(f"{command}\n")
        script = (
            f"{_READ_AS_UTF8 if sent_as_utf8 and not command.isascii() else ''}"
            f"{_GIT_QUIET if self._reads_git(args) else ''}"
            # On one line: after an array left open, bash 5.3 took the assignment on
            # the next line for a program's name.
            f"eval -- {quoted}; __gf_status=$?\n"
            f"printf '\\n{marker}%s{_CWD_END}' {launcher.pwd}\nexit $__gf_status"
        )
        argv, env = launcher.start(script)
        try:
            returncode, out, stderr, left_out = run_shell(
                argv, ctx.cwd, timeout, env,
                room=ctx.output_limit + _SPARE, marker=marker,
            )  # fmt: skip
        except StoppedError as exc:
            stdout, _ = _without_folder(exc.stdout, marker)
            # Stopped as the line with the folder came, it may have only its start.
            last = stdout.rpartition("\n")[2]
            if marker.startswith(last) or last.startswith(marker):
                stdout = stdout.removesuffix(last)
            printed = _printed(stdout, exc.stderr)
            if not printed:
                raise
            text = truncate(printed, ctx.output_limit, exc.left_out)
            # Why it was stopped comes last too: the agent cuts a long result from
            # its start, and what was left looked like a command that had ended.
            raise ToolError(
                f"{exc}\n{PRINTED_UNTIL_THEN}\n{text}\n[command {exc.why}]"
            ) from None
        except OSError as exc:
            if not _too_long(exc):
                raise
            raise ToolError(
                "the command did not run: it is too long to start bash with here "
                f"({len(command):,} characters). Write long text to a file with "
                "write_file, or run several shorter commands"
            ) from None
        stdout, new_cwd = _without_folder(out, marker)
        if new_cwd and Path(new_cwd).is_dir():
            ctx.cwd = Path(new_cwd)

        parts = [_printed(stdout, stderr)]
        if returncode != 0:
            parts.append(f"[exit code {returncode}]")
        # Also without a failing exit code: some shells, such as an old
        # Windows bash.exe, lose it.
        if _PYTHON_MISSING.search(stderr) and (
            hint := python_hint(stderr, bash_pythons())
        ):
            parts.append(hint)
        # Where the shell ended, which the next command starts in: an earlier
        # cd in the same command may have worked.
        parts.append(cd_hint(stderr, ctx.cwd))
        output = "\n".join(p for p in parts if p) or "(no output)"
        return truncate(output, ctx.output_limit, left_out)


def _without_folder(out: str, marker: str) -> tuple[str, str]:
    """What the command printed, without Hearth's line with the folder, and the
    folder, if the line is there."""
    # A background job can still write after bash has exited, so the
    # folder is found by its markers, not as whatever comes last.
    before, marked, rest = out.rpartition(marker)
    folder, ended, after = rest.partition(_CWD_END)
    if marked and ended:
        return before.removesuffix("\n") + after, folder
    return out, ""


def _printed(stdout: str, stderr: str) -> str:
    """What a command printed, as the model is given it."""
    parts = [stdout.rstrip("\n")]
    if stderr.strip():
        parts.append(f"[stderr]\n{stderr.rstrip()}")
    return "\n".join(p for p in parts if p)


def _too_long(exc: OSError) -> bool:
    """Whether a program did not start because its arguments are too long."""
    # Windows' error for that is 206, which Python takes for a missing file.
    return exc.errno == errno.E2BIG or getattr(exc, "winerror", None) == 206


# With this set, whatever its value, Windows looks for a program on the PATH only.
PATH_ONLY = "NoDefaultCurrentDirectoryInExePath"
_SET_BY_HEARTH = "hearth"


def start_only_programs_on_the_path() -> None:
    """Keep programs in the folder Hearth runs in from starting by their name.

    Given a bare name, Windows looks there before it looks on the PATH. So a
    project with a bash.bat in it had its own file run for every command, `ls` in
    readonly mode among them, and one with an npx.cmd in place of an MCP server.
    An empty or relative folder on the PATH does the same, on every system.
    """
    if _WINDOWS:
        os.environ.setdefault(PATH_ONLY, _SET_BY_HEARTH)
    if "PATH" in os.environ:
        os.environ["PATH"] = _same_from_every_folder(os.environ["PATH"])


def _same_from_every_folder(path: str) -> str:
    """The PATH without the folders that depend on where a program is started."""
    # bash reads a ~ on the PATH as the home folder. Others take it for a name.
    folders = [os.path.expanduser(folder) for folder in path.split(os.pathsep)]
    kept = [folder for folder in folders if Path(folder.strip('"')).root]
    # An empty PATH is the folder a program runs in, except on Windows.
    return os.pathsep.join(kept) or ("" if _WINDOWS else os.defpath)


def users_environment() -> dict[str, str]:
    """The environment for what the user runs: as Hearth was started with.

    With PATH_ONLY, a batch file no longer finds the one beside it.
    """
    env = dict(os.environ)
    if (
        env.get(PATH_ONLY.upper()) == _SET_BY_HEARTH
    ):  # Windows' names, as Python gives them
        del env[PATH_ONLY.upper()]
    return env


# So many characters more than the model is shown are kept at both ends of long
# output: for the line with the folder, and the messages that the hints look for.
_SPARE = 1_000_000
# A command that prints more bytes than this is stopped.
_MOST_PRINTED = 1_000_000_000


def run_shell(
    argv: list[str],
    cwd: Path,
    timeout: float,
    env: dict[str, str] | None = None,
    exact: bool = False,
    room: int = sys.maxsize,
    marker: str = "",
) -> tuple[int, str, str, int]:
    """Run a shell; returns (exit code, stdout, stderr, left_out) as soon as it
    exits. env: more variables for it. exact: the output holds names of files, so
    none of it may change. room: of long output, only so many characters are kept
    at each end, and left_out is how many there were between them. marker: how
    the line with the folder begins, which is kept too.

    A background job it starts, such as `python -m http.server &`, keeps the
    output pipes open. Waiting for them to close would wait for the job
    (#78), so each pipe is read on a thread of its own: what comes until bash
    has exited is returned, and what the job prints after that is read and
    thrown away while Hearth runs, so it piles up nowhere. On a timeout, on
    Ctrl+C, or when it has printed too much, the shell is stopped with every
    process it started. After a timeout or too much output, a StoppedError has
    what was printed until then.

    The shell stays in Hearth's process group, the terminal's foreground one:
    in a group of its own, a password prompt from sudo, ssh or git would stop
    it (SIGTTIN) until the timeout, and in a session of its own there would
    be no terminal to ask on. So what it started is found by parent process,
    and on Linux also by a tag in its environment, which every process it
    starts inherits: on Ctrl+C bash exits at once, and its jobs pass to init
    before they can be found by parent. On Windows they are in a job object.
    """
    tag = uuid.uuid4().hex
    too_much = threading.Event()
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env={**users_environment(), **(env or {}), _RUN_TAG: tag},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    with contextlib.closing(_Job(proc)) as job:
        assert proc.stdout is not None and proc.stderr is not None

        def stop() -> bool:  # called by the thread that reads too much
            if proc.poll() is not None:  # bash has exited: its jobs may print on
                return False
            too_much.set()
            _stop_tree(proc, tag, job)
            return True

        out = _Drain(proc.stdout, stop, room, marker, exact)
        err = _Drain(proc.stderr, stop, room)
        stopped = ""  # why, if it was
        try:
            returncode = _wait(proc, timeout)
        except subprocess.TimeoutExpired:
            _stop_tree(proc, tag, job)
            returncode, stopped = -1, f"timed out after {timeout:g}s"
        except BaseException:  # Ctrl+C
            _stop_tree(proc, tag, job)
            raise
        finally:
            if too_much.is_set():
                stopped = f"printed more than {_MOST_PRINTED / 1e9:g} GB"
            # Whatever happened, keep what has come; nothing after it is kept.
            stdout, out_lost = out.take(ended=not stopped)
            stderr, err_lost = err.take(ended=not stopped)
    if stopped:
        raise StoppedError(stopped, stdout, stderr, out_lost + err_lost)
    return returncode, stdout, stderr, out_lost + err_lost


class _Text:
    """What comes from a pipe, read in one charset. See run_shell for the rest."""

    def __init__(
        self, charset: str, errors: str, newlines: bool, room: int, marker: str
    ) -> None:
        # newlines: as subprocess's text mode reads it, with "\r\n" as "\n".
        self.decoder = io.IncrementalNewlineDecoder(
            codecs.getincrementaldecoder(charset)(errors), translate=newlines
        )
        self.room = room
        self.marker = marker
        self.parts: list[str] = []
        self.size = 0
        self.left_out = 0

    def add(self, data: bytes, final: bool = False) -> bool:
        """Add what comes next. False when it is not in this charset."""
        try:
            text = self.decoder.decode(data, final)
        except UnicodeDecodeError:
            return False
        self.parts.append(text)
        self.size += len(text)
        if self.size > 3 * self.room:  # not for every piece: it copies it all
            self._cut()
        return True

    def _cut(self) -> None:
        text = "".join(self.parts)
        end = len(text) - self.room
        line = ""
        # The line with the folder is kept too: a background job can print a lot
        # after it. max and min leave out what the two ends already have of it.
        if (at := text.rfind(self.marker)) >= 0:
            ended = text.find(_CWD_END, at) + len(_CWD_END)
            line = text[max(self.room, at) : min(ended, end)]
        self.parts = [text[: self.room], line, text[end:]]
        self.size = sum(map(len, self.parts))
        self.left_out += len(text) - self.size


class _Drain:
    """Reads a pipe to its end on a thread of its own, keeping what comes
    until take() and throwing away the rest. After _MOST_PRINTED bytes it calls
    stop(), which says whether it stopped the command."""

    SETTLE = 0.05  # seconds without output that end take()'s wait
    MOST = 0.5  # the longest take() waits for output still coming

    def __init__(
        self,
        pipe: io.BufferedReader | Any,
        stop: Callable[[], bool],
        room: int,
        marker: str = "",
        exact: bool = False,
    ) -> None:
        if exact:  # as Python writes the names of files
            charsets = [(sys.getfilesystemencoding(), "surrogateescape")]
        elif os.name == "nt":
            # bash writes UTF-8 there too: read as cp1252, a folder Café came
            # out as CafÃ©, a path to nothing (#356). Other programs may not, so
            # it is read in both, and the second counts if the first cannot be.
            charsets = [("utf-8", "strict"), (locale.getencoding(), "replace")]
        else:
            charsets = [(locale.getpreferredencoding(False), "replace")]
        self.texts = [
            _Text(charset, errors, not exact, room, marker)
            for charset, errors in charsets
        ]
        self.pipe = pipe
        self.stop = stop
        self.last = time.monotonic()
        self.lock = threading.Lock()
        self.done = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        size = 0
        try:
            while chunk := self.pipe.read1(65536):
                with self.lock:
                    self.last = time.monotonic()
                    self._add(chunk)
                size += len(chunk)
                if size > _MOST_PRINTED and self.stop():
                    # With the pipe closed, what still prints ends too: without a
                    # tag or a job object, _stop_tree does not find everything.
                    break
        except (OSError, ValueError):
            pass  # the pipe broke or was closed: what was read is kept
        finally:
            self.pipe.close()
            self.done.set()

    def _add(self, data: bytes, final: bool = False) -> None:
        """Add it in each charset, without those that it is not in."""
        self.texts = [text for text in self.texts if text.add(data, final)]

    def take(self, ended: bool) -> tuple[str, int]:
        """What has come so far, once the pipe has ended or gone quiet, and how
        many characters were left out of it. ended: the command did by itself.
        One that was stopped can have printed half a letter, which is dropped.

        Without a background job the pipe ends with bash. With one, what bash
        wrote before it exited is read within SETTLE.
        """
        start = time.monotonic()
        while not self.done.is_set():
            now = time.monotonic()
            with self.lock:
                quiet = now - self.last
            waited = now - start
            if waited >= self.MOST or (waited >= self.SETTLE and quiet >= self.SETTLE):
                break
            self.done.wait(0.01)
        with self.lock:
            self._add(b"", final=ended)
            text, self.texts = self.texts[0], []  # so nothing more is kept
        return "".join(text.parts), text.left_out


# The environment variable that marks every process one bash call started.
_RUN_TAG = "HEARTH_RUN"


def _wait(proc: subprocess.Popen[bytes], timeout: float) -> int:
    """proc.wait, in short waits, because Ctrl+C can't end a long one on Windows."""
    deadline = time.monotonic() + timeout
    while (left := deadline - time.monotonic()) > 0.2:
        with contextlib.suppress(subprocess.TimeoutExpired):
            return proc.wait(0.2)
    return proc.wait(max(left, 0))


class _Job:
    """On Windows, a job object: it holds the shell and everything that starts.

    The parent of a program in Git Bash has often gone, so taskkill does not
    find it (#553). Closing the job stops nothing: background jobs run on. It
    allows no program to leave it, as Git Bash's would: Windows does not start
    one that asks to (CREATE_BREAKAWAY_FROM_JOB).
    """

    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        """Called as soon as the shell starts, long before it can start a program."""
        # One thread can stop the command as another closes the job.
        self.lock = threading.Lock()
        self.handle: int | None = None
        if sys.platform == "win32":
            shell = int(proc._handle)  # type: ignore[attr-defined]
            self.handle = _kernel32().CreateJobObjectW(None, None)
            if not _kernel32().AssignProcessToJobObject(self.handle, shell):
                self.close()

    def stop(self) -> bool:
        """Stop all that is in it. False if there is no job, or Windows refuses."""
        with self.lock:
            if sys.platform == "win32" and self.handle:
                return bool(_kernel32().TerminateJobObject(self.handle, 1))
            return False

    def close(self) -> None:
        with self.lock:
            if sys.platform == "win32" and self.handle:
                _kernel32().CloseHandle(self.handle)
            self.handle = None


@functools.cache
def _kernel32() -> Any:
    """Windows' functions for job objects."""
    if sys.platform != "win32":
        raise NotImplementedError
    import ctypes.wintypes

    handle = ctypes.wintypes.HANDLE
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p)
    kernel32.CreateJobObjectW.restype = handle
    kernel32.AssignProcessToJobObject.argtypes = (handle, handle)
    kernel32.TerminateJobObject.argtypes = (handle, ctypes.wintypes.UINT)
    kernel32.CloseHandle.argtypes = (handle,)
    return kernel32


def _stop_tree(proc: subprocess.Popen[bytes], tag: str, job: _Job) -> None:
    """Stop the shell and every process it started."""
    if job.stop():
        proc.wait()
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        )
    else:
        # Freeze the tree first, so that nothing in it starts more processes
        # or is handed to init by a parent that exits; then look again.
        stopped: set[int] = set()
        for _ in range(3):
            found = (_tree(proc.pid) | _tagged(tag)) - stopped
            if not found:
                break
            _signal(found, signal.SIGSTOP)
            stopped |= found
        _signal(stopped | {proc.pid}, signal.SIGKILL)
    proc.kill()
    proc.wait()


def _tree(root: int) -> set[int]:
    """root and the processes descended from it, from `ps`."""
    try:
        listing = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid="],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {root}
    children: dict[int, list[int]] = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) == 2 and all(f.isdigit() for f in fields):
            children.setdefault(int(fields[1]), []).append(int(fields[0]))
    tree, todo = {root}, [root]
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in tree:
                tree.add(child)
                todo.append(child)
    return tree


def _tagged(tag: str) -> set[int]:
    """The processes whose environment carries this run's tag (Linux only).

    A process can change its environment, but hardly any do: this catches
    jobs that have left bash's tree, such as one whose parent has exited.
    """
    proc = Path("/proc")
    if not proc.is_dir():
        return set()
    mark = f"{_RUN_TAG}={tag}".encode()
    found: set[int] = set()
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            environ = (entry / "environ").read_bytes()
        except OSError:  # gone, or another user's
            continue
        if mark in environ.split(b"\0"):
            found.add(int(entry.name))
    return found


def _signal(pids: Iterable[int], signum: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, signum)
        except (ProcessLookupError, PermissionError):
            pass  # it has ended, or its number is another user's by now


def git_starts(folder: Path, files: bool = False) -> str | None:
    """The settings of the repository a folder is in with which a git command that
    only reads may start a program: all but the _GIT_HARMLESS ones. Or None.

    They come with a project that was unpacked or copied, or in a folder of one
    that was cloned. The user's own settings for all projects are their choice.
    Git looks into the repositories inside this one as well, with their settings.
    files: the command looks at the project's files, as status and diff do.
    """
    found: set[str] = set()
    folders, looked = [""], 0
    until = time.monotonic() + _MOST_SECONDS
    while folders:
        name = folders.pop()
        if name and not os.path.lexists(folder / name / ".git"):
            continue  # a submodule that was not cloned
        looked += 1
        if looked > _MOST_REPOSITORIES:
            return "settings of too many repositories to read"
        # Before git starts, which opens such a path at once.
        if elsewhere := _git_elsewhere(name, folder):
            return _printable(elsewhere)
        try:
            listed = _git_prints("config --show-scope --list -z", folder, name, until)
            tracked = _git_prints("ls-files --stage -z :/", folder, name, until)
        except ToolError:
            return "settings that could not be read in time"
        except OSError:
            listed = tracked = ""  # no git, or no such folder
        if not listed and not _bash_has_git(folder):
            return None  # so the command cannot run either
        settings = listed.split("\0")
        pairs = list(zip(settings[::2], settings[1::2], strict=False))
        # Not there with a git too old for _GIT_QUIET (2.31).
        if ("command", "core.fsmonitor\nfalse") not in pairs:
            return "settings that could not be read"
        own = [setting for scope, setting in pairs if scope in ("local", "worktree")]
        if name and not own:  # git does not trust its owner here, but may there
            return "settings that could not be read"
        for setting in own:
            key, _, value = setting.partition("\n")
            if key == "core.worktree" and _is_work_tree(folder, name, until):
                continue
            if not (
                _GIT_HARMLESS.fullmatch(key) or _GIT_HARMLESS_VALUE.fullmatch(setting)
            ):
                found.add(_printable(f"{key}={value}"))
        for file in tracked.split("\0"):
            if file.startswith("160000 "):
                path = file.partition("\t")[2]
                # The second: it takes a folder around it for its repository.
                if (_WINDOWS and _NO_WINDOWS_NAME.search(path)) or (
                    name and path.startswith(("./", "../"))
                ):
                    return "settings that could not be read"
                folders.append(f"{name}/{path}".lstrip("/"))
        # Not with a setting that is asked about anyway: git could open what it names.
        if files and not found:
            if elsewhere := _git_elsewhere_inside(folder / name, tracked, until):
                return _printable(elsewhere)
    return "; ".join(sorted(found)) or None


# A path that a git setting names: another file of settings, or the folder of the
# project's files or of its branches. With quotes and `\\`, as it stands in the file.
_GIT_PATH = re.compile(
    r"(?:^|\])[ \t\r]*(?:path|worktree|refstorage)[ \t]*=[ \t]*"
    r'((?:\\\r?\n|\\.|"(?:\\\r?\n|\\.|[^"\\\n])*"|[^"\\\n#;])*)',
    re.IGNORECASE | re.MULTILINE,
)
_GIT_VALUE = re.compile(r'\\\r?\n|\\(.)|"')
# What git takes off such a path: `%(prefix)/` is the folder it is installed in, but
# before a whole path it is nothing, and the folder of the branches is an address.
_GIT_BEFORE_PATH = re.compile(r"^(?:%\(prefix\)/|\w{2,}://)")
# A name that git may read as another one than Python: with a byte that is no
# character or that ends it, or from the folder that a drive is in. Or one in quotes
# that is not plain.
_GIT_UNSURE = re.compile(r'[\x00-\x1f\udc80-\udcff]|^[A-Za-z]:(?![\\/])|^"')
_GIT_QUOTED = re.compile(r'"((?:[^"\\]|\\["\\])*)"')
# How many files that others name are looked into.
_MOST_GIT_FILES = 50


def _git_elsewhere(name: str, folder: Path) -> str | None:
    """What git would open on another computer for the repository in a folder's
    folder, by the text of its files, or None. `.git` can be a file that names the
    repository's folder, and the files in that name more."""
    if not _WINDOWS or bash_launcher().wsl:
        return None
    # Each file or folder to look into, with what it is.
    to_look: list[tuple[str, Path]] = []
    for top in (folder / name, *(() if name else folder.parents)):
        to_look += [("link", top / ".git"), ("repository", top / ".git")]
        if (top / "HEAD").is_file():
            to_look.append(("repository", top))
    followed: set[tuple[str, Path]] = set()
    while to_look:
        kind, path = to_look.pop()
        if kind == "repository":
            if path.is_dir():
                alternates = path / "objects" / "info" / "alternates"
                to_look += [("common", path / "commondir"), ("store", alternates)]
                to_look += [("config", path / "config")]
                to_look += [("config", path / "config.worktree")]
                # Those of its other work trees, whose branches git reads too.
                to_look += [("repository", tree) for tree in path.glob("worktrees/*")]
            continue
        # A list of other stores is in a store, at info/alternates.
        base = path.parent.parent if kind == "store" else path.parent
        for named in _git_names(kind, path):
            if _GIT_UNSURE.search(named):
                return f"a path that may be on another computer, {named}"
            if kind == "config":  # in the other files ~ is a folder's name
                named = _GIT_BEFORE_PATH.sub("", os.path.expanduser(named))
            there = other_computer(named, folder) if computer_named(named) else None
            if there or out_of_share(named, str(base)):
                return f"a path on another computer, {named}"
            leads_to = Path(os.path.normpath(base / named))
            if kind == "store":
                leads_to = leads_to / "info" / "alternates"
            after = (kind if kind in ("store", "config") else "repository", leads_to)
            if after in followed:
                continue
            followed.add(after)
            if len(followed) > _MOST_GIT_FILES:
                return "more files that name others than were looked into"
            to_look.append(after)
    return None


def _git_names(kind: str, path: Path) -> list[str]:
    """The paths that one of a repository's files names."""
    try:
        if not path.is_file():
            return []
        text = path.read_bytes().decode("utf-8", "surrogateescape")
    except OSError:
        return []
    if kind == "config":
        values = (
            m[1].strip(" \t\r") for m in _GIT_PATH.finditer(text.lstrip("\ufeff"))
        )
        return [_GIT_VALUE.sub(lambda m: m[1] or "", v) for v in values if v]
    if kind == "store":
        lines = [line.rstrip("\r") for line in text.split("\n")]
        return [
            _GIT_VALUE.sub(lambda m: m[1] or "", x) if _GIT_QUOTED.fullmatch(x) else x
            for x in lines
            if x and not x.startswith("#")
        ]
    if kind == "link":
        if not text.startswith("gitdir: "):
            return []
        text = text.removeprefix("gitdir: ")
    return [name] if (name := text.rstrip("\r\n")) else []


def _git_elsewhere_inside(folder: Path, tracked: str, until: float) -> str | None:
    """As _git_elsewhere, for the folders of a repository that hold no file of it:
    `git status` looks whether each is a repository too, but for the ignored ones.
    tracked: what `git ls-files --stage -z` prints in that folder."""
    if not _WINDOWS or bash_launcher().wsl:
        return None
    too_many = "more folders than could be looked into in time"
    try:
        said = _git_prints(
            "rev-parse --is-inside-work-tree --show-cdup", folder, "", until
        )
        if not said.startswith("true\n"):
            return None  # so the command has no files to look at either
        top = os.path.normpath(folder / said.removeprefix("true\n").strip("\n"))
        known, modules = {top}, set()
        for file in filter(None, tracked.split("\0")):
            mode, _, name = file.partition("\t")
            path = os.path.normpath(folder / _GIT_ODD_BYTE.sub(_as_git_names_it, name))
            if mode.startswith("160000"):
                modules.add(path)
            # Where a file of the project should be git looks in any case.
            elif os.path.lexists(os.path.join(path, ".git")):
                if found := _git_elsewhere(os.path.relpath(path, top), Path(top)):
                    return found
            while (path := os.path.dirname(path)) not in known and len(path) > len(top):
                known.add(path)
        to_list = list(known)
        while to_list:
            inside: dict[str, str] = {}
            for path in to_list:
                if time.monotonic() > until:
                    return too_many
                for one in _folders_in(path):
                    if one not in known and one not in modules:
                        name = os.path.relpath(one, top).replace("\\", "/")
                        inside[name] = one
            for name in _git_ignores(Path(top), list(inside), until):
                inside.pop(name, None)
            for name, path in inside.items():
                if os.path.lexists(os.path.join(path, ".git")):
                    if len(path) > _LONGEST_FOLDER:
                        return f"a repository too far down to look into, {name}"
                    if found := _git_elsewhere(name, Path(top)):
                        return found
            to_list = list(inside.values())
    except (subprocess.TimeoutExpired, ToolError):
        return too_many
    except OSError:
        return "settings that could not be read"
    return None


# A byte of a file's name that is no character, and the longest path of a folder whose
# .git Windows lets every program look into: git can be told to go further.
_GIT_ODD_BYTE = re.compile(r"[\udc80-\udcff]")
_LONGEST_FOLDER = 200


def _as_git_names_it(odd: re.Match[str]) -> str:
    """What git for Windows makes of such a byte in the name of a file."""
    byte = ord(odd[0]) - 0xDC00
    return chr(byte) if byte >= 0xA0 else f"{byte:02x}"


def _folders_in(path: str) -> list[str]:
    """The folders in a folder but .git, and no links."""
    try:
        with os.scandir(path) as entries:
            return [
                entry.path
                for entry in entries
                if entry.name != ".git"  # git can take .GIT for any folder
                and entry.is_dir(follow_symlinks=False)
                and not entry.is_junction()
            ]
    except (OSError, ValueError):  # gone, not the user's, or no name for Windows
        if len(path) > _LONGEST_FOLDER:
            raise OSError(errno.ENAMETOOLONG, "may be too long") from None
        return []


def _git_ignores(top: Path, names: list[str], until: float) -> list[str]:
    """Which of these folders the repository ignores. Git opens none of them here."""
    git = shutil.which("git")
    if not names or not git:
        return []
    done = subprocess.run(
        [git, "-c", "core.fsmonitor=false", "check-ignore", "-z", "--stdin"],
        cwd=top,
        env=users_environment(),
        input="\0".join(names).encode("utf-8", "replace"),
        capture_output=True,
        timeout=max(until - time.monotonic(), 0.1),
        check=False,
    )
    return done.stdout.decode("utf-8", "replace").split("\0")


def _is_work_tree(folder: Path, name: str, until: float) -> bool:
    """Whether the files of a folder's repository are in that folder, as those of
    a submodule are, whose settings name it. The first may also be further up."""
    try:
        said = _git_prints(
            "rev-parse --is-inside-work-tree --show-cdup", folder, name, until
        )
    except (OSError, ToolError):
        return False
    return said.startswith("true\n") and (not name or said == "true\n\n")


def _git_prints(command: str, folder: Path, name: str, until: float) -> str:
    """What git prints for the repository in a folder's folder, without bash: on
    Windows, each program that bash starts takes 0.2 s. Git itself starts none
    here, whatever the settings are, and gets one as _GIT_QUIET gives it, which
    shows whether it can."""
    launcher = bash_launcher()
    git = shutil.which("git")
    if not (launcher.wsl or git):
        raise FileNotFoundError("git")
    argv = [*launcher.argv[:-1], "git"] if launcher.wsl else [str(git)]
    count = os.environ.get("GIT_CONFIG_COUNT", "")
    at = int(count) if count.isdecimal() else 0
    env = {
        "GIT_CONFIG_COUNT": str(at + 2),
        f"GIT_CONFIG_KEY_{at}": "core.fsmonitor",
        f"GIT_CONFIG_VALUE_{at}": "false",
        # In Windows a project's could take the variables below away from git.
        f"GIT_CONFIG_KEY_{at + 1}": "core.unsetenvvars",
        f"GIT_CONFIG_VALUE_{at + 1}": "PERL5LIB",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_ALLOW_PROTOCOL": "none",
    }
    if launcher.wsl:  # it takes over only the variables that this one names
        env["WSLENV"] = ":".join([*env, *filter(None, [os.environ.get("WSLENV")])])
    left = max(until - time.monotonic(), 0.1)
    argv += ["-C", f"./{name}", *command.split()]
    return run_shell(argv, folder, left, env, exact=True)[1]


def _bash_has_git(folder: Path) -> bool:
    try:
        argv = [*bash_launcher().argv, "-c", "command -v git"]
        return run_shell(argv, folder, _MOST_SECONDS)[0] == 0
    except (OSError, ToolError):
        return False


def _printable(text: str) -> str:
    """Text from run_shell(exact=True), with bytes of no character as `\\xe9`."""
    data = text.encode(sys.getfilesystemencoding(), "surrogateescape")
    return data.decode(sys.getfilesystemencoding(), "backslashreplace")


def bash_reads_otherwise(command: str) -> bool:
    """Whether bash may make other words of the command than those it shows.

    An option that bash puts together itself, from a variable or from braces,
    is not in the words that `is_read_only_command` looks at. Wildcards are not
    looked for: `mark_wildcards` is for them. Nor is `~`, which gives a path.
    """
    # Two backslashes in a row are still refused, as they were when Git Bash got
    # one of them. It gets both now (#409), so bash makes nothing else of them.
    if "\\\\" in command or not _PLAIN_DOLLARS.fullmatch(command):
        return True
    unquoted = _QUOTED.sub("_", command)
    if _SPLITS_WORDS.search(unquoted):
        return True
    for word in re.split(r"[ \t]", unquoted):
        # Braces are expanded for a list or a range, so `{}` and `HEAD@{1}`
        # stay as they are. From the first { to the last }, because bash may
        # pass over a } before the comma: `{a},b}` is `a}` and `b`.
        inside = word.partition("{")[2].rpartition("}")[0]
        if "," in inside or ".." in inside:
            return True
    return False


def _paths_after_a_colon(words: list[str]) -> list[bool]:
    """For each word of a command, whether its program looks for a path after a
    colon in it: `git show HEAD://HOST/x`, `file -m a://HOST/x`.

    To other programs a web address is no path. Nor is it one in what `git log`
    searches for, as in `git log -S https://a.test`. That is only sure of a word
    after options that take no value: in `git log -O -S HEAD://HOST/x` the `-S`
    is a file's name.
    """
    git = words[:1] == ["git"] and not READ_ONLY_GIT.isdisjoint(words[1:2])
    colons = [git or words[:1] == ["file"]] * len(words)
    if git and words[1] == "log":
        at = 2
        while at < len(words) and _GIT_LOG_FLAG.fullmatch(words[at]):
            at += 1
        for index, word in enumerate(words):
            if word.startswith(("-S", "-G", "--grep=")) or (
                index == at + 1 and words[at] in ("-S", "-G", "--grep")
            ):
                colons[index] = False
    return colons


def _computer_in_word(word: str, colon: bool, cwd: Path | None) -> str | None:
    """The other computer that a word of a command names, or None.

    A path can begin the word or follow an option, as in `-f//HOST/x` and
    `--file=//HOST/x`. Where colon says so it can follow a colon too, and what
    git reads there first: `:!//HOST/x`, `:^//HOST/x`, `:(literal)//HOST/x`. To
    a `file` made for Windows a `;` does what the colon does. A search pattern
    such as `//TODO` looks the same, and costs a question.
    """
    word = word.lstrip("<")
    if _FOLDER_BASH_IS_IN.match(word) or _WINDOWS_NAMES.search(word.replace("\\", "/")):
        return word
    # A path that only says where it is from the working folder, as `../../x`.
    for one in (word, word.partition("=")[2]):
        if one.startswith("~/"):  # bash fills that in
            if found := out_of_share(one[2:], os.path.expanduser("~")):
                return found
    option = _OPTION_BEFORE_PATH.match(word)
    relative = [word[option.end() :] if option else word]
    if not option:
        relative += [word.partition("=")[2], word.partition("@")[2]]
    if colon:
        # The `..` of a range, as in `git log HEAD^..`, is no path.
        relative += [one for one in re.split(r"[:;)!^]", word)[1:] if one != ".."]
    for one in relative:
        if found := out_of_share(one, str(cwd or "")):
            return found
    for begins in _COMPUTER_BEGINS.finditer(word):
        before = word[: begins.start()]
        if before.endswith((":", ";", ")", "!", "^")):
            path = colon
        else:
            # After a @ it is the file that curl sends: `-d @//HOST/x`.
            path = not before or before.startswith("-") or before.endswith(("=", "@"))
        if path and (found := other_computer(word[begins.start() :], cwd)):
            return found
    return None


def _computer_in_address(word: str, cwd: Path | None) -> str | None:
    """The other computer in a file:// address, as `git clone file://HOST/x` has
    it, or None. file:///C:/x and file://C:/x are here; file:////HOST/x is not. The
    whole word for one with more addresses than a command needs."""
    for count, begins in enumerate(_FILE_ADDRESS.finditer(word)):
        if count == 50:
            return word
        path = unquote(word[begins.end() :][:_LONGEST_PATH])
        # What is left of it once the `..` are taken out may be after any of them.
        rests = (path[m.end() :][:300] for m in _DOTS_BEFORE_SLASHES.finditer(path))
        for rest in (path, *rests):
            name = rest.lstrip("\\/")
            slashes = rest.removesuffix(name)
            if slashes in ("/", "///") or re.match(r"[A-Za-z]:", name):
                continue
            if found := other_computer(f"//{name}", cwd):
                return found
    return None


def _curl_may_open_a_file(word: str) -> bool:
    """Whether a word with braces or brackets may be a file's address to curl, which
    makes one address of each choice in them. In `{"a":{"b":1}}` none is."""
    for address in _CURL_ADDRESS.finditer(word):
        scheme, rest = address[1].lower(), address[2]
        if scheme == "file":
            if re.search(r"[{}\[\]]", rest):
                return True
        elif re.search(r"[{\[]", scheme):
            letters = iter(scheme)
            if "-" in scheme or all(letter in letters for letter in "file"):
                return True
    return False


def _computer_in_sed(script: str, cwd: Path | None) -> str | None:
    """The other computer whose file a sed script reads or writes, as in
    `r //HOST/share/x`, or None."""
    if replaces := _SED_REPLACES.match(script):
        # In brackets, as in `s/[/]r //`, a slash ends nothing for sed, so with one
        # it has to be the whole script.
        whole = replaces.end() == len(script) and "[" not in script[: replaces.start(1)]
        if whole or "[" not in script:
            script = script[replaces.end() :]
    for begins in _SED_FILE.finditer(script):
        path = script[begins.end() :][:_LONGEST_PATH]
        if found := other_computer(path, cwd):
            return found
        if _WINDOWS_NAMES.match(path.replace("\\", "/")):
            return path
    return None


def _is_searched_for(words: list[str], at: int) -> bool:
    """Whether the // at a place in a command is text: to echo, or what grep and
    rg search for, as in `grep -c // a.js`. In `grep -r x //` it is a folder."""
    program = words[0]
    if program not in ("grep", "rg"):
        return program == "echo"
    value = False  # whether the option before a word takes it
    for index, word in enumerate(words[1:], 1):
        if value:
            value = False
            if index == at:
                return False
        elif _SEARCH_VALUE[program].fullmatch(word):
            value = True
        elif not word.startswith("-"):
            if index < at:
                return False  # this is what it searches for
        elif not (
            _SEARCH_OPTION.fullmatch(word)
            or _OWN_SEARCH_OPTION[program].fullmatch(word)
            or (index == at - 1 and _BEFORE_A_PATTERN.fullmatch(word))
        ):
            return False
    return True


def _list_among_files(words: list[str], cwd: Path | None) -> str | None:
    """A file here whose name a wildcard of the command makes an option that
    reads the names of files from a list, as --files0-from=x does of `wc *`."""
    options = _NAME_LISTS.get(words[0], ()) if words else ()
    if not options or not any(map(_may_become_an_option, words[1:])):
        return None
    try:
        names = os.listdir(cwd or Path.cwd())
    except OSError:
        return None
    return next(
        (n for n in sorted(names) if any(_is_unsafe_option(n, o) for o in options)),
        None,
    )


def mark_wildcards(command: str) -> str:
    """The command with WILDCARD_MARK for each wildcard that bash would fill in."""
    return _WILDCARD.sub(lambda m: WILDCARD_MARK if m[1] else m[0], command)


def _simple_commands(command: str) -> list[str]:
    """The simple commands in one with no newline. A separator in quotes or after a
    backslash is text, as in bash. One in a comment still splits, which at worst
    costs a question."""
    marked = _SEPARATOR.sub(lambda m: "\n" if m[1] else m[0], command)
    return marked.split("\n")


def is_read_only_command(
    command: str, split: Callable[[str], list[str]] = _simple_commands
) -> bool:
    """Conservative: true only for simple commands that cannot change anything."""
    # A space in place of each, so that removing one never joins two words.
    command = _HARMLESS_REDIRECT.sub(" ", command)
    if (
        not command.strip()
        or _UNSAFE_SHELL.search(command)
        or bash_reads_otherwise(command)
    ):
        return False
    for segment in split(mark_wildcards(command)):
        try:
            words = shlex.split(segment)
        except ValueError:
            return False
        if words and (_connects(words) or not _is_read_only_program(words)):
            return False
    return True


def _connects(words: list[str]) -> bool:
    """Whether a `<` among the words reads from the network."""
    return any(
        word.startswith("<") and (word.lstrip("<") or after).startswith(_NETWORK_FILES)
        for word, after in zip(words, [*words[1:], ""], strict=True)
    )


def _may_become_an_option(arg: str) -> bool:
    """Whether a file's name can make an option of arg, as `--pre=x` does of `*`.

    The name begins with what is before the first wildcard, so `./*` and
    `src/*.py` cannot.
    """
    before, wildcard, _ = arg.partition(WILDCARD_MARK)
    return bool(wildcard) and (not before or before.startswith("-"))


def _is_unsafe_option(arg: str, option: str, takes_value: str = "") -> bool:
    """Whether arg gives option, however it is spelled.

    `-o` is also the o of `tree -ao out.txt`: programs read several one-letter
    options from one word. `--set` is also `date --se`: GNU programs take a
    long option cut short.
    """
    if arg.startswith(option):
        return True
    if option.startswith("--"):
        name = arg.partition("=")[0]
        return len(name) > 2 and option.startswith(name)
    if len(option) != 2 or not arg.startswith("-") or arg.startswith("--"):
        return False
    for letter in arg[1:]:
        if letter == option[1]:
            return True
        if letter in takes_value:
            return False  # the rest of the word is this option's value
    return False


def _option_words(program: str, args: list[str]) -> Iterator[str]:
    """args without the words that are the value of the option before them."""
    separate = _NEXT_WORD_VALUES.get(program, ())
    attached = _VALUE_OPTIONS.get(program, "")
    is_value = False
    for arg in args:
        if not is_value:
            yield arg
        is_value = not is_value and _wants_next_word(arg, separate, attached)


def _wants_next_word(arg: str, separate: tuple[str, ...], attached: str) -> bool:
    """Whether arg ends in an option that takes the next word as its value."""
    if arg.startswith("--"):
        # Cut short as well (`--da`). A name that could be two options is
        # refused by the program, so it does not matter what follows it.
        return (
            len(arg) > 2
            and "=" not in arg
            and any(o.startswith(arg) for o in separate if o.startswith("--"))
        )
    if not arg.startswith("-"):
        return False
    for position, letter in enumerate(arg[1:], start=2):
        if letter in attached:
            # The first option with a value takes the rest of the word, and
            # the next word only when nothing is left of this one.
            return position == len(arg) and f"-{letter}" in separate
    return False


def _is_read_only_program(words: list[str]) -> bool:
    program, args = words[0], words[1:]
    unsafe = UNSAFE_OPTIONS.get(program, ())
    takes_value = _VALUE_OPTIONS.get(program, "")
    if unsafe and any(_may_become_an_option(a) for a in args):
        return False
    if unsafe and any(
        _is_unsafe_option(a, u, takes_value)
        for a in _option_words(program, args)
        for u in unsafe
    ):
        return False
    if (_WINDOWS and not bash_launcher().wsl) and any(
        _is_unsafe_option(a, o) for a in args for o in _NAME_LISTS.get(program, ())
    ):
        return False
    # Given a time with no option, `date 010100002030` sets the clock (#104).
    if program == "date" and any(
        not word.startswith(("-", "+")) for word in _option_words(program, args)
    ):
        return False
    if program == "git":
        if not args:
            return False
        if args[0] in READ_ONLY_GIT:
            return True
        allowed = READ_ONLY_GIT_LISTING.get(args[0])
        return allowed is not None and all(a in allowed for a in args[1:])
    return program == "find" or program in READ_ONLY_COMMANDS


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "Read a text, PDF, Word, Excel or PowerPoint file. Lines are numbered. "
        "Use offset/limit for big files."
    )
    parameters = _obj(
        ["path"],
        path=_str("File path"),
        offset=_int("First line to read, from 1 (default 1)"),
        limit=_int("Most lines to read (default 400)"),
    )
    max_bytes = 5 * 1024 * 1024
    path_kind = "file"
    shows_state = True

    def adapt(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        args, renamed = super().adapt(args)
        args, ranged = self._line_range(args)
        return args, "\n".join(note for note in (renamed, ranged) if note)

    def _line_range(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """Read a first and last line as offset and limit.

        Left as they are when offset or limit is also given, or when a line
        number is not a whole number: the call then fails as before.
        """
        for first_key, last_key in LINE_RANGES:
            if first_key not in args and last_key not in args:
                continue
            if "offset" in args or "limit" in args:
                return args, ""
            try:
                first = int(args.get(first_key) or 1)
                last = int(args[last_key]) if last_key in args else None
            except (TypeError, ValueError):
                return args, ""
            adapted = {k: v for k, v in args.items() if k not in (first_key, last_key)}
            adapted["offset"] = max(first, 1)
            if last is not None:
                adapted["limit"] = max(last - adapted["offset"] + 1, 1)
            given = ", ".join(
                f"{k}={args[k]}" for k in (first_key, last_key) if k in args
            )
            wanted = ", ".join(
                f"{k}={adapted[k]}" for k in ("offset", "limit") if k in adapted
            )
            note = (
                f"(read_file takes offset and limit, not {first_key} and "
                f"{last_key}: read {given} as {wanted}.)"
            )
            return adapted, note
        return args, ""

    def _lines(self, path: Path) -> list[str]:
        size = path.stat().st_size
        if is_document(path):
            # Read as text, then numbered and cut like any other file (#165).
            if size > MAX_DOCUMENT_BYTES:
                raise ToolError(f"{path} is larger than 50 MB")
            try:
                return document_text(path).splitlines()
            except DocumentError as error:
                raise ToolError(str(error)) from error
        if size > self.max_bytes:
            raise ToolError(f"{path} is larger than 5 MB; use bash with head or grep")
        shown = _shown(path.read_bytes(), 4096)
        if shown is None:
            raise ToolError(
                f"{path} looks like a binary file. read_file reads text files "
                f"and {DOCUMENT_FORMATS} files"
            )
        return shown[0].splitlines()

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        path = ctx.resolve(str(args["path"]))
        if not path.is_file():
            raise ctx.missing("file", path)
        lines = self._lines(path)
        offset = max(int(args.get("offset") or 1), 1)
        limit = max(int(args.get("limit") or 400), 1)
        chosen = lines[offset - 1 : offset - 1 + limit]
        if not chosen:
            return f"(file has {len(lines)} lines; nothing at line {offset})"
        # A file gets the usual output limit, cut between lines. Given more,
        # Qwen3.5-4B forgot the request: after the first 12,000 characters of
        # a 646-line file it carried on writing the code where the read
        # stopped. Replayed with the read cut shorter, it searched for what
        # it was asked about at up to 6,760 characters; at 8,458 it edited a
        # line it had not seen, and at 10,159 it made no call (#58).
        budget = ctx.output_limit
        width = len(str(offset + len(chosen)))
        shown: list[str] = []
        size = 0
        for number, line in enumerate(chosen, start=offset):
            entry = f"{number:>{width}}  {line}"
            if len(entry) > budget:
                entry = f"{entry[:budget]} ... [line cut: {len(line)} characters]"
            if shown and size + len(entry) > budget:
                break
            shown.append(entry)
            size += len(entry) + 1
        body = "\n".join(shown)
        next_line = offset + len(shown)
        if remaining := len(lines) - (next_line - 1):
            body += (
                f"\n... ({remaining} more lines; read again with offset {next_line})"
            )
        return body


class WriteFileTool(Tool):
    name = "write_file"
    description = "Create a file or replace its whole contents."
    parameters = _obj(
        ["path", "content"],
        path=_str("File path"),
        content=_str("The complete new contents"),
    )
    default_kind = "write"

    def coerce(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """Turn an object or a list for a .json file into the JSON it stands for.

        A call made as JSON can hold the contents so, and they were written as
        Python has them, {'debug': True} (#387). Turned into text here, the
        user is asked about what will be written. In any other file it is not
        clear what was meant: check_args refuses it.
        """
        args, note = super().coerce(args)
        content = args.get("content")
        name = str(args.get("path"))
        if not isinstance(content, (dict, list)) or not name.lower().endswith(".json"):
            return args, note
        try:
            text = json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False)
        except (ValueError, RecursionError):  # 1e999, or nested too deep
            return args, note
        wrote = (
            f"(content takes text, not {_NOT_TEXT[type(content)]}; wrote it as JSON.)"
        )
        return {**args, "content": f"{text}\n"}, "\n".join(filter(None, (note, wrote)))

    def repair(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[dict[str, Any], str]:
        """Read a path bash printed as the file it names (#356), and a name with
        a \ufffd as the one it was shown for (#422).

        Nothing else is corrected: the file may be a new one.
        """
        given = args.get("path")
        if not isinstance(given, str):
            return args, ""
        meant = as_named(ctx.from_bash(given, new=True), ctx.cwd)
        return {**args, "path": meant}, ""

    def asks_always(self, args: dict[str, Any], cwd: Path | None = None) -> bool:
        """To replace a file by a path that as_named found: the model can't write
        such a name, and may have meant a new file. So the user sees which file
        it is, in auto mode too (#422)."""
        path = str(args.get("path"))
        if encode_text(path).decode() == path or other_computer(path, cwd):
            return False
        return os.path.isfile((cwd or Path()) / os.path.expanduser(path))

    def confirm_note(self, args: dict[str, Any], cwd: Path | None = None) -> str:
        note = super().confirm_note(args, cwd)
        if not self.asks_always(args, cwd):
            return note
        replaces = (
            "This replaces a file that is there. The model can't spell its path, "
            "which is not valid UTF-8, so it may have meant a new file."
        )
        return f"{replaces} {note}".rstrip()

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        path = ctx.resolve(str(args["path"]))
        _refuse_special(str(args["path"]), ctx)
        existed = path.exists()
        content = str(args["content"])
        # Excel reads a CSV file in the encoding it saved it in (#389).
        encoding = _kept_encoding(path)
        if existed and uses_crlf(path, encoding) and "\r\n" not in content:
            content = content.replace("\n", "\r\n")
        if encoding.mark:  # encode writes it, and one is enough
            content = content.removeprefix("\ufeff")
        now = ""
        if why := _unfit(content, encoding):
            now = f". It was saved as {encoding.codec}, {why}, so it is UTF-8 now"
            encoding = _UTF8
        data = _encoded(content, encoding)  # before a folder is made, too
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        verb = "Replaced" if existed else "Created"
        return f"{verb} {path} ({len(content.splitlines())} lines){now}"


class EditFileTool(Tool):
    name = "edit_file"
    description = (
        "Replace exact text in a file. old_text must match the file exactly, "
        "including indentation, and appear once unless replace_all is true."
    )
    parameters = _obj(
        ["path", "old_text", "new_text"],
        path=_str("File path"),
        old_text=_str("Exact text to find"),
        new_text=_str("Replacement text"),
        replace_all={"type": "boolean", "description": "Replace every match"},
    )
    default_kind = "write"
    path_kind = "file"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        path = ctx.resolve(str(args["path"]))
        if not path.is_file():
            raise ctx.missing("file", path)
        old, new = str(args["old_text"]), str(args["new_text"])
        if not old:
            raise ToolError("old_text is empty; use write_file to create a file")
        data = path.read_bytes()
        known = _decoded(data)
        if known is None:
            raise _not_known(path, data)
        text, encoding = known
        if encoding.mark:  # not in text, but `cat` in bash shows it to the model
            old = old.removeprefix("\ufeff") or old
            new = new.removeprefix("\ufeff")
        # The space can be in new_text only, with the name right in old_text,
        # and the edit would put PAGE_ SIZE in the file (#183). Done before
        # the search, as the re-indenting matches take new_text as it is.
        new, respaced = _join_names_in(old, new)
        found = _find_edit(old, new, text)
        if not found.times:
            # Qwen3.5 writes a space after an underscore in a name, PAGE_ SIZE
            # for PAGE_SIZE, in old_text and new_text alike, and types it
            # again however the file is shown to it (#181). Read as one name,
            # in both.
            joined = _UNDERSCORE_SPACE.sub("", old)
            if joined != old:
                retry = _find_edit(joined, _UNDERSCORE_SPACE.sub("", new), text)
                if retry.times:
                    spaced = list(dict.fromkeys(_SPACED_NAME.findall(old)))
                    read = ", ".join(
                        f"{name} as {_UNDERSCORE_SPACE.sub('', name)}"
                        for name in spaced
                    )
                    found = retry._replace(loose=f"{retry.loose}; read {read}")
            if not found.times:
                raise _not_found(old, text)
        old, new, count, loose, pattern, reindent = found
        if respaced:
            loose += f"; read {respaced} in new_text"
        if old == new:
            # Checked after the search: when old_text is not in the file,
            # that is the more useful thing to say.
            raise ToolError(
                "old_text and new_text are the same, so nothing would change; "
                "the file was not edited"
            )
        if count > 1 and not args.get("replace_all"):
            raise ToolError(
                f"old_text appears {count} times; add surrounding lines to make it "
                "unique, or set replace_all"
            )
        if pattern is not None:
            crlf = "\r\n" in text

            def fill(match: re.Match[str]) -> str:
                out = reindent(match) if reindent else new
                if out is None:  # a match whose depths did not line up
                    return match.group(0)
                return _to_crlf(out) if crlf else out

            text = pattern.sub(fill, text)
        else:
            text = text.replace(old, new)
        path.write_bytes(_encoded(text, encoding))
        plural = "s" if count > 1 else ""
        return f"Edited {path} ({count} replacement{plural}{loose})"


class ReplaceInFilesTool(Tool):
    """Replace a name in every file under a folder, in one call.

    Asked to rename a function everywhere, Qwen3.5 has to write the old name
    in one edit after another, and it does not manage to: it changes the
    import and not the call below it, skips a file, or cuts the name short
    ("return fetch_") and breaks the line. It passed the benchmark's
    three-file rename in about one run of three. Here it names old and new
    once and the tool does the repeating.
    """

    name = "replace_in_files"
    description = (
        "Replace a name in every file at once. Use it to rename something everywhere."
    )
    parameters = _obj(
        ["old", "new"],
        old=_str("Text to find, matched as a whole word"),
        new=_str("Replacement"),
        path=_str("File or folder (default: working directory)"),
    )
    default_kind = "write"
    path_kind = "file or folder"
    files_listed = 20
    lines_listed = 10

    def summary(self, args: dict[str, Any]) -> str:
        return f"{args.get('old', '')} -> {args.get('new', '')}"

    def confirm_note(self, args: dict[str, Any], cwd: Path | None = None) -> str:
        if args.get("path"):
            return super().confirm_note(args, cwd)
        return f"In every file under {cwd or Path.cwd()}"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        old, new = str(args["old"]), str(args["new"])
        if not old.strip():
            raise ToolError("old is empty")
        if old == new:
            raise ToolError("old and new are the same, so nothing would change")
        root = ctx.resolve(str(args.get("path") or "."))
        if not root.exists():
            raise ctx.missing("file or folder", root)
        base = root.parent if root.is_file() else root
        name_of = ctx.names_in(base)
        word = _whole_word(old)
        changed: list[str] = []
        places = searched = in_longer = in_hidden = in_linked = 0
        failed: list[str] = []
        other: list[str] = []  # files with old in them that are not UTF-8 (#389)
        damaged: list[str] = []  # and those that edit_file can't change either
        too_large: list[str] = []
        # A file, its encoding, its name, its text, and the places in it.
        hits: list[tuple[Path, _Encoding, str, str, int]] = []
        for file in [root] if root.is_file() else _walk_files(root):
            if file.is_symlink():
                continue
            read = _text_of(file)
            if isinstance(read, _Unread):
                if read is _Unread.TOO_LARGE:
                    too_large.append(name_of(file))
                continue
            text, encoding = read
            found = len(word.findall(text))
            if utf8 := encoding is not None and encoding.codec == "utf-8":
                searched += 1
                in_longer += text.count(old) - found
            if not found:
                continue
            relative = file.relative_to(base)
            if any(part.startswith(".") for part in relative.parts[:-1]):
                in_hidden += found  # saved runs and tool data, not the project
            elif file != root and not file.resolve().is_relative_to(root):
                in_linked += found  # through a junction, which os.walk goes into
            elif encoding is None:
                damaged.append(name_of(file))
            elif not utf8:
                other.append(name_of(file))
            else:
                hits.append((file, encoding, name_of(file), text, found))
        # Nothing is written before every file is read: a value in several
        # places is refused whole, not after the first file has changed.
        if sum(found for *_, found in hits) > 1 and not _holds_a_name(old):
            raise self._not_a_name(old, word, hits, other + damaged)
        for file, encoding, name, text, found in hits:
            try:
                # Each has new in it, so text that can't be saved stops at the first,
                # before that one is written.
                file.write_bytes(_encoded(word.sub(lambda _: new, text), encoding))
            except OSError as exc:
                failed.append(f"{name}: {exc.strerror or exc}")
                continue
            changed.append(f"{name}: {found}")
            places += found
        left = []
        if in_longer:
            left.append(
                f"Left alone: {_count(in_longer, 'place')} where {old} is part of "
                "a longer word. Use grep to see them."
            )
        if in_hidden:
            left.append(f"Left alone: {_count(in_hidden, 'place')} in hidden folders.")
        if in_linked:
            left.append(
                f"Left alone: {_count(in_linked, 'place')} in folders that are "
                f"linked from here and not in {root}."
            )
        if other:
            line = (
                f"Left alone, not UTF-8: {', '.join(_first(other, self.files_listed))}."
            )
            if _holds_a_name(old):
                line += " Change them with edit_file."
            elif not hits:
                line += " Change each line you mean with edit_file."
            # Else a value was changed in its one place, and the 10 in another
            # file may be something else, as in _not_a_name.
            left.append(line)
        if damaged:
            left.append(
                "Left alone, not UTF-8, and Hearth can't tell the encoding: "
                f"{', '.join(_first(damaged, self.files_listed))}. Tell the user so."
            )
        if too_large:
            names = ", ".join(_first(too_large, self.files_listed))
            left.append(f"Not looked at, over 2 MB: {names}.")
        left += [f"Could not write {line}" for line in failed]
        if not changed:
            nothing = f"{old} was not found in {_count(searched, 'file')}"
            raise ToolError(". ".join(line.rstrip(".") for line in [nothing, *left]))
        head = (
            f"Replaced {old} with {new} in {_count(places, 'place')} "
            f"in {_count(len(changed), 'file')}:"
        )
        return "\n".join([head, *_first(changed, self.files_listed), *left])

    def _not_a_name(
        self,
        old: str,
        word: re.Pattern[str],
        hits: list[tuple[Path, _Encoding, str, str, int]],
        not_utf8: list[str],
    ) -> ToolError:
        """Refuse a value that stands in several places, and list their lines.

        Asked to change `PERISHABLE_RESTOCK_AT = 10` to 5, Qwen3.5 sent old
        "10" and new "5": `FROZEN_RESTOCK_AT = 10` fifteen lines up became 5
        as well, and the model reported that as done (#179). A name means the
        same thing wherever it stands, and a value does not, so the model is
        shown each line, as grep shows it, to pick from with edit_file.
        """
        lines: list[str] = []
        for *_, name, text, _ in hits:
            for match in word.finditer(text):
                number = text.count("\n", 0, match.start()) + 1
                start = text.rfind("\n", 0, match.start()) + 1
                end = text.find("\n", match.start())
                line = text[start : len(text) if end < 0 else end].strip()
                entry = f"{name}:{number}: {line[:120]}"
                if entry not in lines[-1:]:  # twice in one line is one line
                    lines.append(entry)
        places = sum(found for *_, found in hits)
        more = len(lines) - self.lines_listed
        if more > 0:
            lines = [*lines[: self.lines_listed], f"... and {more} more lines"]
        if not_utf8:
            names = ", ".join(_first(not_utf8, self.files_listed))
            lines.append(f"It is also in files that are not UTF-8: {names}")
        return ToolError(
            f"{old} is not a name: it is in {places} places, and replace_in_files "
            "would change them all.\n" + "\n".join(lines) + "\n"
            "Change each line you mean with edit_file."
        )


def _first(files: list[str], listed: int) -> list[str]:
    more = len(files) - listed
    if more <= 0:
        return files
    return [*files[:listed], f"... and {more} more files"]


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


# A word that can be a name: it starts with a letter or an underscore, and
# not in the middle of a longer word, so not the `px` of 5px or the `e` of 1e9.
_NAME = re.compile(r"(?<!\w)[^\W\d]\w*")
# Words that are values in one language or another, whatever their case.
_VALUE_WORDS = frozenset(
    {"true", "false", "none", "null", "nil", "yes", "no", "on", "off"}
)


def _holds_a_name(text: str) -> bool:
    """Whether text has a name in it: not only a value such as 10, "5" or True."""
    return any(word.lower() not in _VALUE_WORDS for word in _NAME.findall(text))


def _whole_word(text: str) -> re.Pattern[str]:
    """A pattern for text that does not match inside a longer name."""
    start = r"(?<!\w)" if text[:1].isalnum() or text[:1] == "_" else ""
    end = r"(?!\w)" if text[-1:].isalnum() or text[-1:] == "_" else ""
    return re.compile(start + re.escape(text) + end)


class _Unread(Enum):
    """Why _text_of gives no text for a file."""

    BINARY = "binary"
    DOCUMENT = "PDF or Office"
    TOO_LARGE = "too large"
    SPECIAL = "not a regular file"
    FAILED = "could not be read"


# grep and replace_in_files read no larger file when they go through a folder.
_SEARCHED_BYTES = 2 * 1024 * 1024


def _text_of(
    path: Path, max_bytes: int = _SEARCHED_BYTES
) -> tuple[str, _Encoding | None] | _Unread:
    """A file's text and encoding, as _shown gives them, or why there is none.

    A PDF can be all ASCII, and holds the length of its text and where each
    part starts (#385), so a PDF or Office file is none by its name. A pipe or a
    device is not opened, as that can wait forever (#461). Line endings are kept
    as they are.
    """
    if is_document(path):
        return _Unread.DOCUMENT
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            return _Unread.SPECIAL
        with path.open("rb") as handle:
            data = handle.read(2048)
            if b"\0" in data and not data.startswith(tuple(_MARKS)):
                return _Unread.BINARY  # before the rest of it is read
            if os.fstat(handle.fileno()).st_size > max_bytes:
                return _Unread.TOO_LARGE
            data += handle.read()
    except OSError:
        return _Unread.FAILED
    return _shown(data, 2048) or _Unread.BINARY


class _Found(NamedTuple):
    """Where edit_file's old_text is in a file, and what replaces it."""

    old: str
    new: str
    times: int
    # Empty for an exact match; otherwise how it matched, for the result,
    # and the pattern that found it.
    loose: str = ""
    pattern: re.Pattern[str] | None = None
    reindent: Callable[[re.Match[str]], str | None] | None = None


def _find_edit(old: str, new: str, text: str) -> _Found:
    """Find old in text: as written, then ignoring blank lines, then indentation."""
    if "\r\n" in text:
        # The model writes \n; match and keep the file's Windows line endings.
        crlf_old = _to_crlf(old)
        if crlf_old in text:
            old, new = crlf_old, _to_crlf(new)
    count = text.count(old)
    if count:
        return _Found(old, new, count)
    # Small models miscount blank lines (PEP 8 puts two between functions),
    # so try again ignoring them, and trailing spaces.
    pattern = _loose_pattern(old)
    count = len(pattern.findall(text)) if pattern else 0
    if count:
        return _Found(old, new, count, ", matched ignoring blank lines", pattern)
    # They also misjudge indentation: Qwen3.5 sends a line that is 4 spaces
    # deep 4 spaces deeper, and every line after it (#73). Allow the same
    # shift on every line, and shift new_text too.
    pattern = _indent_pattern(old)
    matches = list(pattern.finditer(text)) if pattern else []
    if matches:
        reindent, loose = _reindenter(old, new, matches)
        return _Found(old, new, len(matches), loose, pattern, reindent)
    # Or a def line right and its body 4 spaces too deep: each depth in
    # old_text stands for one depth in the file.
    level, matches = _level_matches(old, text)
    if matches:
        by_depth, loose = _level_reindenter(old, new, matches)
        return _Found(old, new, len(matches), loose, level, by_depth)
    return _Found(old, new, 0)


# A space after an underscore inside a name, as in PAGE_ SIZE (#181), and a
# name written with such spaces.
_UNDERSCORE_SPACE = re.compile(r"(?<=\w_) (?=\w)")
_SPACED_NAME = re.compile(r"\w*_(?: \w*_)* \w+")


def _join_names_in(old: str, new: str) -> tuple[str, str]:
    """new with a name like PAGE_ SIZE read as PAGE_SIZE where old has PAGE_SIZE.

    The same name with and without the space can only be the slip (#183). A
    name old_text has with the space, or not at all, is left as it is. Also
    returns what was read so, for the result: "PAGE_ SIZE as PAGE_SIZE".
    """
    read = []
    for name in dict.fromkeys(_SPACED_NAME.findall(new)):
        joined = _UNDERSCORE_SPACE.sub("", name)
        if name in old or not re.search(rf"(?<!\w){re.escape(joined)}(?!\w)", old):
            continue
        # joined is word characters only, so it has no \ to read as a group.
        new = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", joined, new)
        read.append(f"{name} as {joined}")
    return new, ", ".join(read)


# How alike, from 0 to 1, a line of the file must be to one of old_text's to
# be offered in its place. In #178's inventory.py, the made-up names scored
# 0.94 to 0.99 against the line meant, and other sections' lines (SPICES_ for
# PERISHABLES_) at most 0.87.
_CLOSE_LINE = 0.9


def _not_found(old: str, text: str) -> ToolError:
    """old_text is not in the file: name the lines it was probably meant to be.

    Qwen3.5 edits a line it has not read yet under a name it made up from the
    file's other sections (PERISHABLES_RESTOCK_AT for PERISHABLE_RESTOCK_AT),
    and then searches for that name again and again (#178). For each line of
    old_text that is not in the file, the file's lines that differ from it by
    a letter or two are named, as read_file numbers them. A line with more
    than three such lines gets none: better nothing than the wrong one.
    """
    lines = text.splitlines()
    present = {line.strip() for line in lines}
    wanted = [s for s in (line.strip() for line in old.splitlines()) if s]
    missing = [s for s in wanted if s not in present]
    numbers: set[int] = set()
    matcher = difflib.SequenceMatcher(autojunk=False)
    for line in missing[:5]:
        matcher.set_seq2(line)
        close = []
        for number, candidate in enumerate(lines, start=1):
            matcher.set_seq1(candidate.strip())
            if (
                matcher.real_quick_ratio() >= _CLOSE_LINE
                and matcher.quick_ratio() >= _CLOSE_LINE
                and matcher.ratio() >= _CLOSE_LINE
            ):
                close.append(number)
        if len(close) <= 3:
            numbers.update(close)
    message = "old_text was not found; read the file and copy it exactly"
    if not numbers:
        return ToolError(message)
    width = len(str(max(numbers)))
    shown = "\n".join(f"{n:>{width}}  {lines[n - 1]}" for n in sorted(numbers))
    closest = "line is" if len(numbers) == 1 else "lines are"
    return ToolError(
        f"old_text was not found. The closest {closest}:\n{shown}\n"
        "Copy old_text from the file exactly."
    )


def _loose_pattern(old: str) -> re.Pattern[str] | None:
    """A regex for old that allows any number of blank lines between its lines.

    Trailing spaces and Windows line endings are allowed too. Returns None when
    old has fewer than two non-blank lines, where this would match nothing new.
    """
    lines = [line.rstrip() for line in old.replace("\r\n", "\n").split("\n")]
    lines = [line for line in lines if line.strip()]
    if len(lines) < 2:
        return None
    return re.compile(_LINE_BREAK.join(re.escape(line) for line in lines))


def _indent_pattern(old: str) -> re.Pattern[str] | None:
    """A regex for old's lines indented by some other amount, the same for all.

    Only whole lines match. Group 1 is what the file has in place of the
    indentation old's lines share, so lines indented by different amounts
    relative to old do not match. Blank lines and trailing spaces are allowed,
    as in _loose_pattern. When old starts or ends with a line break, the match
    takes in the file's line break there, as an exact match would: otherwise
    deleting lines would leave an empty line. Returns None when old has no
    non-blank line.
    """
    lines = _content_lines(old)
    if not lines:
        return None
    common = _shared_indent(lines)
    start, end = _pattern_ends(old)
    # In a group of its own: a line can begin with a digit (#435).
    body = (_LINE_BREAK + r"(?:\1)").join(
        re.escape(line[len(common) :]) for line in lines
    )
    return re.compile(start + r"^([ \t]*)" + body + end, re.MULTILINE)


# Between two of old's lines: any blank lines, and trailing spaces.
_LINE_BREAK = r"[ \t]*\r?\n(?:[ \t]*\r?\n)*"


def _pattern_ends(old: str) -> tuple[str, str]:
    """What a pattern for old's lines starts and ends with. When old starts or
    ends with a line break, the match takes in the file's line break there."""
    head, tail = _blank_ends(old)
    start = r"\r?\n" if head else ""
    end = r"[ \t]*(?:\r?\n|\Z)" if tail else r"[ \t]*(?=\r?$)"
    return start, end


def _new_lines(old: str, new: str) -> list[str]:
    """new_text's lines, less the blank lines at its ends that a match of
    old's lines would not take in.

    A match takes in at most one line break at each end of old's lines, and
    none of the blank lines beyond it. Blank lines that old has beyond that,
    new_text drops too, or they would add to the file.
    """
    head, tail = _blank_ends(old)
    lines = new.replace("\r\n", "\n").split("\n")
    for end, blanks in ((0, head - 1), (-1, tail - 1)):
        for _ in range(blanks):
            if len(lines) > 1 and not lines[end].strip():
                lines.pop(end)
    return lines


def _reindenter(
    old: str, new: str, matches: list[re.Match[str]]
) -> tuple[Callable[[re.Match[str]], str], str]:
    """How to replace each match of _indent_pattern(old), and what to report.

    new_text is shifted as old_text was: the indentation old's lines share is
    swapped for the match's. Raises ToolError when that would take a line of
    new_text below no indentation, or mixes tabs and spaces in a way that has
    no clear answer.
    """
    common = _shared_indent(_content_lines(old))
    new_lines = _new_lines(old, new)
    found = {match.group(1) for match in matches}
    texts = {indent: _shift(new_lines, common, indent) for indent in found}
    if found == {common}:
        note = ", matched ignoring blank lines"
    elif len(found) == 1:
        note = (
            f", matched ignoring indentation: the file has {_describe(*found)} "
            f"where old_text has {_describe(common)}, and new_text was "
            "re-indented to match"
        )
    else:
        note = ", matched ignoring indentation, and new_text was re-indented"
    return lambda match: texts[match.group(1)], note


def _level_matches(
    old: str, text: str
) -> tuple[re.Pattern[str] | None, list[re.Match[str]]]:
    """Where old's lines are in text, each at its own depth, and the depths
    line up.

    They line up when each depth in old stands for one depth in the file and
    deeper stays deeper (see _depth_map). Spaces only, and two lines at least.
    Returns the pattern, which may also match places that do not line up, and
    the matches that do.
    """
    lines = _content_lines(old)
    if len(lines) < 2 or any("\t" in _lead(line) for line in lines):
        return None, []
    start, end = _pattern_ends(old)
    body = _LINE_BREAK.join(r"( *)" + re.escape(line.lstrip(" ")) for line in lines)
    pattern = re.compile(start + "^" + body + end, re.MULTILINE)
    depths = [len(_lead(line)) for line in lines]
    matches = [
        m
        for m in pattern.finditer(text)
        if _depth_map(depths, [len(lead) for lead in m.groups()])
    ]
    return pattern, matches


def _depth_map(old: list[int], found: list[int]) -> dict[int, int] | None:
    """Each depth in old with the depth the file has for it, or None when one
    depth in old has two in the file, or a deeper one is not deeper there."""
    depths: dict[int, int] = {}
    for depth, there in zip(old, found, strict=True):
        if depths.setdefault(depth, there) != there:
            return None
    order = sorted(depths)
    if any(depths[a] >= depths[b] for a, b in zip(order, order[1:], strict=False)):
        return None
    return depths


def _level_reindenter(
    old: str, new: str, matches: list[re.Match[str]]
) -> tuple[Callable[[re.Match[str]], str | None], str]:
    """How to replace each match of _level_matches, and what to report.

    Each line of new_text goes to the file's depth for its own depth in
    old_text. A depth old_text does not have keeps its distance from the
    nearest one shallower than it; one between two of old_text's depths has
    no clear answer, and raises ToolError.
    """
    lines = _content_lines(old)
    depths = [len(_lead(line)) for line in lines]
    new_lines = _new_lines(old, new)
    texts: dict[int, str] = {}
    first: dict[int, int] = {}
    for match in matches:
        mapping = _depth_map(depths, [len(lead) for lead in match.groups()])
        if mapping is None:  # _level_matches keeps only those that line up
            continue
        first = first or mapping
        texts[match.start()] = _redepth(new_lines, mapping)
    order = sorted(first)
    note = (
        ", matched ignoring indentation: old_text's lines are indented "
        f"{_spaces([*order])} where the file's are indented "
        f"{_spaces([first[d] for d in order])}, and new_text was re-indented to "
        "match"
    )
    if len(matches) > 1:
        note = ", matched ignoring indentation, and new_text was re-indented"
    return lambda match: texts.get(match.start()), note


def _redepth(lines: list[str], depths: dict[int, int]) -> str:
    order = sorted(depths)
    out = []
    for line in lines:
        rest = line.lstrip(" ")
        if not rest.strip():
            out.append(line)
            continue
        if rest.startswith("\t"):
            raise ToolError(_cannot_redepth())
        depth = len(line) - len(rest)
        below = [d for d in order if d <= depth]
        above = [d for d in order if d > depth]
        if below and depth not in depths and above:
            raise ToolError(_cannot_redepth())
        base = below[-1] if below else order[0]
        size = depths[base] + depth - base
        if size < 0:
            raise ToolError(_cannot_redepth())
        out.append(" " * size + rest)
    return "\n".join(out)


def _cannot_redepth() -> str:
    return (
        "old_text was found only with other indentation, and new_text could not "
        "be re-indented to match; copy the indentation from the file"
    )


def _lead(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _spaces(depths: list[int]) -> str:
    """[0, 4, 8] as "0, 4 and 8 spaces"."""
    *rest, last = [str(d) for d in depths]
    return (f"{', '.join(rest)} and {last}" if rest else last) + " spaces"


def _shift(lines: list[str], common: str, indent: str) -> str:
    out = []
    for line in lines:
        rest = line.lstrip(" \t")
        lead = line[: len(line) - len(rest)]
        if not rest:
            out.append(line)
        elif lead.startswith(common):
            out.append(indent + lead[len(common) :] + rest)
        elif not (lead + common + indent).strip(" "):
            size = len(lead) + len(indent) - len(common)
            if size < 0:
                raise ToolError(_cannot_shift(common, indent))
            out.append(" " * size + rest)
        else:
            raise ToolError(_cannot_shift(common, indent))
    return "\n".join(out)


def _cannot_shift(common: str, indent: str) -> str:
    return (
        f"old_text was found only with {_describe(indent)} where it has "
        f"{_describe(common)}, and new_text could not be re-indented to match; "
        "copy the indentation from the file"
    )


def _content_lines(text: str) -> list[str]:
    lines = (line.rstrip() for line in text.replace("\r\n", "\n").split("\n"))
    return [line for line in lines if line]


def _blank_ends(text: str) -> tuple[int, int]:
    """How many line breaks text has before its first and after its last
    non-blank line. text must have a non-blank line."""
    lines = text.replace("\r\n", "\n").split("\n")
    head = next(i for i, line in enumerate(lines) if line.strip())
    tail = next(i for i, line in enumerate(reversed(lines)) if line.strip())
    return head, tail


def _shared_indent(lines: list[str]) -> str:
    leads = [line[: len(line) - len(line.lstrip(" \t"))] for line in lines]
    return os.path.commonprefix(leads)


def _describe(indent: str) -> str:
    if not indent:
        return "no indentation"
    spaces, tabs = indent.count(" "), indent.count("\t")
    parts = [
        f"{n} {word}{'s' if n > 1 else ''}"
        for n, word in ((spaces, "space"), (tabs, "tab"))
        if n
    ]
    return " and ".join(parts)


def uses_crlf(path: Path, encoding: _Encoding) -> bool:
    """Whether the first line of a file ends as on Windows, as far as read_file
    reads."""
    try:
        with path.open("rb") as handle:
            data = handle.read(ReadFileTool.max_bytes)
    except OSError:
        return False
    # As text: in UTF-16, the bytes of "\n" can be half of two other letters.
    first, end, _ = data.decode(encoding.codec, errors="replace").partition("\n")
    return bool(end) and first.endswith("\r")


def _to_crlf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\n", "\r\n")


class _Encoding(NamedTuple):
    """How a file holds its text: in a codec, after a byte order mark or none."""

    codec: str
    mark: bytes = b""

    def encode(self, text: str) -> bytes:
        return self.mark + text.encode(self.codec)


_UTF8 = _Encoding("utf-8")
# UTF-16 without its mark can't be told from a binary file.
_MARKS = {
    codecs.BOM_UTF8: "utf-8",
    codecs.BOM_UTF16_LE: "utf-16-le",
    codecs.BOM_UTF16_BE: "utf-16-be",
}


def _decoded(data: bytes) -> tuple[str, _Encoding] | None:
    """A file's text, without its byte order mark, and the encoding it is in.

    Windows PowerShell's > writes UTF-16, and Excel's plain CSV is in the
    Windows code page (#389). Encoding the text gives the same bytes again, so
    an edit changes nothing else. None for bytes that are no text Hearth knows.
    """
    mark = next((mark for mark in _MARKS if data.startswith(mark)), b"")
    codec = _MARKS.get(mark, "utf-8")
    try:
        text = data[len(mark) :].decode(codec)
    except UnicodeDecodeError:
        return None if mark else _in_code_page(data)
    # UTF-32's mark begins as UTF-16's does, and a binary file can too.
    if codec != "utf-8" and "\0" in text:
        return None
    return text, _Encoding(codec, mark)


def _in_code_page(data: bytes) -> tuple[str, _Encoding] | None:
    """Bytes that are not valid UTF-8 as text in the Windows code page, if they are.

    Not when it has at least as many good UTF-8 characters outside ASCII as bad
    places: a UTF-8 file with one damaged byte is still UTF-8, and each good
    accent in it would become two wrong characters. One good character is no
    sign of UTF-8. Text in a code page has some by chance, as nearly every
    page of Chinese, Japanese or Korean does.
    """
    read = data.decode("utf-8", errors="ignore")
    good = len(read) - len(read.encode("ascii", errors="ignore"))
    marked = data.decode("utf-8", errors="replace")
    bad = marked.count("\ufffd") - read.count("\ufffd")
    if b"\0" in data or good >= bad:
        return None
    encoding = _Encoding(_code_page())
    try:
        text = data.decode(encoding.codec)
        # cp932 has two codes for some characters, and writes only one of them.
        return (text, encoding) if encoding.encode(text) == data else None
    except UnicodeError:
        return None


def _code_page() -> str:
    """The encoding of text that is not Unicode: the one Windows is set to.

    Nothing on Linux says which one a file from Windows is in. There, and on a
    Windows set to UTF-8, it is taken to be the most common one.
    """
    page = locale.getencoding() if _WINDOWS else "utf-8"
    return "cp1252" if codecs.lookup(page).name == "utf-8" else page


def _shown(data: bytes, start: int) -> tuple[str, _Encoding | None] | None:
    """A file's text to read or search, and the encoding to write it back in.

    Bytes that _decoded does not know are read as UTF-8 with U+FFFD for the bad
    ones, and have no encoding. None for a binary file: one with a NUL among
    its first bytes, as many as start says, that is not UTF-16.
    """
    known = _decoded(data)
    utf16 = known is not None and known[1].codec.startswith("utf-16")
    if b"\0" in data[:start] and not utf16:
        return None
    return known or (data.decode("utf-8", errors="replace"), None)


def _kept_encoding(path: Path) -> _Encoding:
    """The encoding for a file's new contents: the one it has, or UTF-8 when it
    is new, empty, no text Hearth knows or too big for read_file."""
    try:
        if path.is_file() and path.stat().st_size <= ReadFileTool.max_bytes:
            known = _decoded(path.read_bytes())
            return known[1] if known else _UTF8
    except OSError:  # writing it will say what is wrong
        pass
    return _UTF8


def _not_known(path: Path, data: bytes) -> ToolError:
    """Refuse to change a file whose bytes _decoded does not know."""
    place = ""
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as error:
        line = data.count(b"\n", 0, error.start) + 1
        place = f" (line {line} has the byte 0x{data[error.start]:02X})"
    return ToolError(
        f"{path} is not valid UTF-8{place}, and Hearth can't tell what encoding "
        "it is in, so nothing was changed. Tell the user so"
    )


def _reads_back(text: str, encoding: _Encoding) -> bool:
    known = _decoded(encoding.encode(text))
    return known is not None and known[0] == text


def _unfit(text: str, encoding: _Encoding) -> str:
    """Why text can't be saved in an encoding and read again, to follow the
    encoding's name, or "" when it can.

    In cp1252, ß and a closing quote have the two bytes of one UTF-8 character.
    With few other accents, the file then counts as damaged UTF-8 (_in_code_page):
    Hearth could save it once, and then neither read it right nor edit it again.
    """
    if encoding.codec == "utf-8":
        return ""
    try:
        if _reads_back(text, encoding):
            return ""
    except UnicodeEncodeError as error:
        character = text[error.start]
        if "\ud800" <= character <= "\udfff":
            return ""  # half an emoji, which _encoded refuses in every encoding
        # With its code, as it may be a space that looks like any other.
        return f"which has no {character!r} (U+{ord(character):04X})"
    runs = re.findall(r"[^\0-\x7f]+", text)
    # When each of them can be read, a NUL makes the file a binary one.
    part = next((run for run in runs if not _reads_back(run, encoding)), "\0")
    return f"in which Hearth could not read {part!r} again"


def _encoded(text: str, encoding: _Encoding = _UTF8) -> bytes:
    """Text as the bytes to write, for before the file is opened.

    Opening a file to write empties it, so with half of an emoji in the text,
    which has no bytes in UTF-8, the old contents were lost (#387).
    """
    if why := _unfit(text, encoding):
        raise ToolError(
            f"the file is saved in the encoding {encoding.codec}, {why}, so nothing "
            "was written. Write something else in its place, or leave it out"
        )
    try:
        return encoding.encode(text)
    except UnicodeEncodeError as error:
        # By its code: the character itself can't be sent or printed either.
        raise ToolError(
            f"the text has U+{ord(text[error.start]):04X} in it, which is only half "
            "of a character such as an emoji and can't be saved, so nothing was "
            "written. Write the whole character, or leave it out"
        ) from error


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:  # a broken symlink, or a file deleted mid-walk
        return 0.0


def _walk_files(root: Path) -> Iterator[Path]:
    """The files under root, with those in hidden folders after all the rest.

    A project can keep bulky data in a hidden folder (.claude/ with saved
    runs). Searched first, as the alphabet puts it, such a folder fills
    grep's output before a source file is reached. Hidden folders are still
    searched: .github/ is worth finding.
    """
    hidden: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        wanted = sorted(d for d in dirnames if d not in SKIP_DIRS)
        last = {d for d in wanted if _is_hidden(Path(dirpath) / d)}
        hidden += [Path(dirpath) / d for d in wanted if d in last]
        dirnames[:] = [d for d in wanted if d not in last]
        for filename in sorted(filenames):
            yield Path(dirpath) / filename
    for folder in hidden:
        if not folder.is_symlink():  # like os.walk, which does not follow links
            yield from _walk_files(folder)


def _is_hidden(folder: Path) -> bool:
    """Whether a folder is hidden: by its name, or as Windows hides AppData."""
    if folder.name.startswith("."):
        return True
    if os.name != "nt":
        return False
    try:
        attributes = getattr(folder.lstat(), "st_file_attributes", 0)
    except OSError:  # deleted mid-walk
        return False
    return bool(attributes & stat.FILE_ATTRIBUTE_HIDDEN)


# glob and grep stop after this many seconds and give what they have (#426). A
# home folder can hold hundreds of thousands of files, which took minutes.
_WALK_SECONDS = 20
CUT_SHORT = f"Not complete: stopped after {_WALK_SECONDS} seconds"
FILES_LEFT = f"{CUT_SHORT}, before every file was looked at."
_FOR_THE_MODEL = " What is not shown here"  # from here on the user does not see it


class _Walk:
    """The files under root, or root itself if it is a file, until time is up."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.until = math.inf  # a file given alone is always searched
        self.note = ""  # for the model, once files were left out

    def __iter__(self) -> Iterator[Path]:
        if self.root.is_file():
            yield self.root
            return
        self.until = time.monotonic() + _WALK_SECONDS
        for file in _walk_files(self.root):
            if self.is_over():
                self.leave_out()
                return
            yield file

    def is_over(self) -> bool:
        return time.monotonic() > self.until

    def leave_out(self) -> None:
        self.note = (
            f"{FILES_LEFT}{_FOR_THE_MODEL} may still exist. To search the rest, give a "
            "smaller folder as path."
        )


# File names that hold tests: test_x.py and x_test.py (pytest, unittest),
# x.test.js and x.spec.ts (Jest, Vitest, Mocha), x_test.go.
_TEST_FILE = re.compile(
    r"^(test_\w+\.py|\w+_test\.(py|go)|[\w.-]+\.(test|spec)\.(js|jsx|ts|tsx|mjs))$"
)


def find_test_files(root: Path, look_at: int = 5000) -> list[str]:
    """The test files under root, as paths relative to it; at most look_at
    files are looked at, so a big project costs no more than a small one."""
    found = []
    for n, path in enumerate(_walk_files(root)):
        if n >= look_at:
            break
        if _TEST_FILE.match(path.name):
            found.append(path.relative_to(root).as_posix())
    return found


NO_FILES = "No files matched."
NO_MATCHES = "No matches in "


class GlobTool(Tool):
    name = "glob"
    description = "Find files by name pattern, such as **/*.py. Newest first."
    parameters = _obj(
        ["pattern"],
        pattern=_str("Glob pattern"),
        path=_str("Folder to search (default: working directory)"),
    )
    limit = 200
    path_kind = "folder"
    shows_state = True

    def summary(self, args: dict[str, Any]) -> str:
        """With the folder, which repair may have taken out of the pattern."""
        pattern, path = super().summary(args), args.get("path")
        return f"{pattern} in {path}" if path else pattern

    def found_nothing(self, args: dict[str, Any], result: str) -> bool:
        return result.startswith(NO_FILES)

    def repair(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[dict[str, Any], str]:
        """Search the folder that a pattern leads to: .. for ../*.pdf (#388).

        Patterns are matched inside the folder searched, so that one and a whole
        path found nothing. The folder becomes the path here, for the permission
        check and the user to see, and is corrected if wrong as any path is.

        One exception: a whole path beside a path given is not corrected to a
        folder outside that one. /src beside backend may well mean backend/src,
        and files from the project's own src are no answer. run reports /src.
        """
        folder, rest = self._leads_to(args, ctx)
        # With nothing left, as of ~/, no file could match in there.
        if not folder or not rest or _is_root(folder, ctx.cwd):
            return super().repair(args, ctx)
        moved = {**args, "path": folder.rstrip("/"), "pattern": rest}
        fixed, note = super().repair(moved, ctx)
        own, _ = _split_pattern(str(args["pattern"]), os.name == "nt")
        # A folder with a .. was joined to the path given, so it is not own.
        if note and args.get("path") and folder == own:
            given = self._given(args, ctx)
            used = ctx.resolve(str(fixed["path"]))
            if given is None or not used.is_relative_to(given):
                return {**moved, "path": ctx.from_bash(moved["path"])}, ""
        return fixed, note

    def check_args(self, args: dict[str, Any], ctx: ToolContext | None = None) -> None:
        """Refuse a pattern such as /**/*.py as well, which repair leaves alone:
        a search of the whole disk can take minutes (#388)."""
        super().check_args(args, ctx)
        if ctx is None:
            return
        try:
            folder, _ = self._leads_to(args, ctx)
        except (OSError, ValueError):  # a broken path, for run to report
            return
        if folder and _is_root(folder, ctx.cwd):
            pattern = str(args["pattern"])
            start, _ = _split_pattern(pattern, os.name == "nt")
            raise ToolError(
                f"{pattern} would search the whole disk. Give the folder to search "
                f"in path, or leave out the {start} at the start of the pattern"
            )

    def _leads_to(self, args: dict[str, Any], ctx: ToolContext) -> tuple[str, str]:
        """The folder the pattern leads to, from the path given, and what is
        left of the pattern. Two empty strings when it leads nowhere else."""
        pattern, given = str(args.get("pattern")), str(args.get("path") or "")
        windows = os.name == "nt"
        folder, rest = _split_pattern(pattern, windows)
        if folder.startswith("~/") or _is_whole(folder, windows):
            if beside := self._given(args, ctx):
                # Beside a path outside the working directory, it may begin as
                # the names found there do. run matches such a one (#355).
                shown = _folder_shown(beside, ctx)
                if shown and any(q.startswith(shown) for q in _patterns(pattern)):
                    return "", ""
        elif folder:
            folder = posixpath.join(given, folder)
            if _TWO_SLASHES.match(folder):  # see _split_pattern
                return "", ""
        return folder, rest

    def _given(self, args: dict[str, Any], ctx: ToolContext) -> Path | None:
        """The folder given as the path, corrected if wrong. None without one, or
        for one on another computer, which is not looked at here."""
        path = str(args.get("path") or "")
        if not path or _TWO_SLASHES.match(path):
            return None
        fixed, _ = super().repair(args, ctx)
        return ctx.resolve(str(fixed["path"]))

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        root = ctx.resolve(str(args.get("path") or "."))
        if not root.is_dir():
            raise ctx.missing("folder", root)
        name_of = ctx.names_in(root)
        walk = _Walk(root)
        # Each time is read as its file is found, so that this counts too.
        dated = [
            (_mtime(file), file)
            for file in _matching(walk, _patterns(str(args["pattern"])), ctx)
        ]
        if not dated:
            return f"{NO_FILES}\n{walk.note}".rstrip()
        dated.sort(key=lambda item: item[0], reverse=True)
        matches = [file for _, file in dated]
        lines: list[str] = []
        size = 0
        for match in matches[: self.limit]:
            line = name_of(match)
            if lines and size + len(line) > ctx.output_limit:
                break
            lines.append(line)
            size += len(line) + 1
        # The count, so that a question of how many is answered by the tool:
        # gpt-oss read the four files listed here as three, every time (#116).
        total = f"{len(matches)} file{'' if len(matches) == 1 else 's'}"
        so_far = " found so far" if walk.note else ""
        if len(matches) > len(lines):
            total += so_far or " in all"
            lines.append(f"... and {len(matches) - len(lines)} more ({total})")
        else:
            lines.append(f"({total}{so_far})")
        return "\n".join([*lines, walk.note]).rstrip()


_BRACES = re.compile(r"\{([^{}]*,[^{}]*)\}")


def _expand_braces(pattern: str, most: int = 64) -> list[str]:
    """One pattern per choice in `*.{json,toml}`, as a shell would read it.

    Models write such patterns, and without this they match nothing.
    """
    patterns = [pattern]
    while len(patterns) <= most:
        expanded: list[str] = []
        for item in patterns:
            found = _BRACES.search(item)
            if found is None:
                expanded.append(item)
                continue
            head, tail = item[: found.start()], item[found.end() :]
            expanded += [head + choice + tail for choice in found[1].split(",")]
        if expanded == patterns:
            break
        patterns = expanded
    return patterns


# The ./ a model writes before a pattern, once or more.
_THIS_FOLDER = re.compile(r"\A(?:\./+)+")
_PATTERN_WILDCARD = re.compile(r"[*?\[{]")
# How a path to a folder on another computer begins: //server/share.
_TWO_SLASHES = re.compile(r"[\\/]{2}")


def _patterns(text: str) -> list[str]:
    """The patterns to match files against, for one as a model writes it."""
    return [_clean_pattern(q, os.name == "nt") for q in _expand_braces(text)]


def _clean_pattern(pattern: str, windows: bool) -> str:
    """A pattern written as the names it is matched against are (#388).

    ./src/*.py is src/*.py, and so is src\\*.py on Windows. Elsewhere a file's
    name can have a backslash in it.
    """
    if windows:
        pattern = pattern.replace("\\", "/")
    return _THIS_FOLDER.sub("", pattern)


def _is_whole(path: str, windows: bool) -> bool:
    """Whether a path or a pattern begins at the top of a disk."""
    return path.startswith("/") or (
        windows and re.match(r"[A-Za-z]:/", path) is not None
    )


def _split_pattern(pattern: str, windows: bool) -> tuple[str, str]:
    """The folder a pattern leads to, ending in a slash, and the pattern in it.

    That is what stands before the first wildcard, when it is a whole path,
    begins with ~/ or has a `..` in it. For any other pattern, such as
    src/*.py, the folder is empty. So it is for //server/share/*.py: a folder
    on another computer has to be named in path. Goes by the text alone.
    """
    text = _clean_pattern(pattern, windows)
    wildcard = _PATTERN_WILDCARD.search(text)
    end = text.rfind("/", 0, wildcard.start() if wildcard else len(text)) + 1
    folder = text[:end]
    leads_out = (
        _is_whole(folder, windows)
        or folder.startswith("~/")
        or ".." in folder.split("/")
    )
    if not leads_out or _TWO_SLASHES.match(text):
        return "", pattern
    return folder, text[end:]


def _whole_pattern(pattern: str, ctx: ToolContext) -> str:
    """A pattern that begins with a whole path or ~/, for a file's whole path.

    Files are found under the resolved name of the folder searched, and the
    model writes the one it was shown: through a link, or as bash printed it.
    So the folder is resolved here too. Empty for any other pattern.
    """
    windows = os.name == "nt"
    if not _is_whole(pattern, windows) and not pattern.startswith("~/"):
        return ""
    folder, rest = _split_pattern(pattern, windows)
    if not folder:  # //server/share: see _split_pattern
        return pattern
    try:
        top = ctx.resolve(ctx.from_bash(folder)).as_posix().rstrip("/")
    except (OSError, ValueError):  # a broken path
        return pattern
    return f"{glob.escape(top)}/{rest}"


# Where WSL's bash has the drives: /mnt/c is all of C:, and /mnt all of them.
_WSL_DRIVES = re.compile(r"mnt(?:\\[A-Za-z])?")


def _is_root(folder: str, cwd: Path) -> bool:
    """Whether a folder is the top of a disk, by its text alone.

    abspath reads the text as the system does: Windows drops dots and spaces
    from the end of a name, so C:/... is C:/ there. The top of a drive as bash
    names it counts on Windows too, but not /c alone (see _BASH_DRIVE).
    """
    windows, named = os.name == "nt", posixpath.normpath(folder)
    if windows and (drive := _BASH_DRIVE.match(named)):  # as from_bash reads it
        folder = f"{drive[1]}:/{named[drive.end() :]}"
    path = os.path.abspath(os.path.join(cwd, os.path.expanduser(folder)))
    inside = os.path.splitdrive(path)[1].strip(os.sep)
    if windows and folder.startswith("/") and _WSL_DRIVES.fullmatch(inside):
        return True
    return not inside


def _folder_shown(folder: Path, ctx: ToolContext) -> str:
    """How the names begin that a search of a folder gives: src/, or nothing
    for the working directory."""
    return ctx.names_in(folder)(folder / "x")[:-1]


def _matching(walk: _Walk, patterns: list[str], ctx: ToolContext) -> Iterator[Path]:
    """The files of a walk that match a pattern.

    A pattern is matched against the path inside the folder searched, or against
    the file's whole path if it is one itself. When no file matches so, one
    taken from the names that glob and grep give may: src/app/*.py, with src as
    the folder. Only one that begins with that folder, as */*.py would find
    src/top.py, which is in no folder of src (#355). For a file given alone any
    may, since there is no other file to find by mistake.
    """
    alone = walk.root.is_file()
    folder = walk.root.parent if alone else walk.root
    name_of = ctx.names_in(folder)
    begins = tuple(_shown_forms(_folder_shown(folder, ctx)) - {""})
    named = [q for q in patterns if alone or q.startswith(begins)]
    whole = [q for p in patterns if (q := _whole_pattern(p, ctx))]
    by_path = any("/" in q for q in patterns)  # else the name alone decides
    found = False
    by_name: list[Path] = []
    for file in walk:
        inside = file.relative_to(folder).as_posix() if by_path else file.name
        if any(_glob_match(inside, q) for q in patterns) or any(
            _glob_match(file.as_posix(), q) for q in whole
        ):
            found = True
            yield file
        elif not found and any(_glob_match(name_of(file), q) for q in named):
            by_name.append(file)
    if not found:
        yield from by_name


def _glob_match(relative: str, pattern: str) -> bool:
    # A name in the pattern can be one as the model was shown it (#422).
    if "\ufffd" in pattern and (shown := _shown_forms(relative)) != {relative}:
        return any(_glob_match(text, pattern) for text in shown)
    if "/**/" in pattern and _glob_match(relative, pattern.replace("/**/", "/")):
        return True  # src/**/*.py matches src/a.py too
    if pattern.startswith("**/"):
        # **/x matches x at the top level too.
        return fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(
            relative, pattern[3:]
        )
    if "/" not in pattern:
        return fnmatch.fnmatch(relative.rsplit("/", 1)[-1], pattern)
    return fnmatch.fnmatch(relative, pattern)


# Without a repeat, a choice in a group or a group that comes again (\1), there is one
# way to match at each place in a line. Then re needs a few seconds at most, if the
# lengths of the pattern and the text multiplied are no more than this.
_CAN_BE_SLOW = re.compile(r"[*+?{]|\([^|]*\||\\[1-9]")
_SOON_DONE = 10**9


class _LineSearch:
    """The lines of one text after another that match a pattern, for 20 seconds.

    Python's re can't be stopped in the middle of a line, and no other thread of
    Hearth runs until it is done. `(a+)+$` took hours for forty letters, and so
    does `.*a.*b.*c` for a line of 2 MB (#523). So a search that can be slow is
    done in a process of its own, which ends itself when time is up. It takes
    0.1 seconds to start, which most searches do without.
    """

    def __init__(self, regex: re.Pattern[str], preview: int) -> None:
        self.regex, self.preview = regex, preview
        self.can_be_slow = bool(_CAN_BE_SLOW.search(regex.pattern))
        self.out_of_time = False
        self.process: subprocess.Popen[bytes] | None = None

    def _start(self) -> None:
        # A second more than the walk has, which then ends between two files, as its
        # note says, unless one file alone takes that long.
        seconds = _WALK_SECONDS + 1
        self.until = time.monotonic() + seconds
        hidden = None
        if sys.platform == "win32":  # the window it gets if Hearth has none
            hidden = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW)
        self.process = subprocess.Popen(
            # With nothing to import from but Python's own modules.
            [sys.executable, "-I", "-S", line_search.__file__],
            cwd=Path(sys.executable).parent,  # not the project's folder
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            startupinfo=hidden,
        )
        self._send((self.regex.pattern, self.regex.flags, self.preview, seconds))

    def _send(self, value: Any) -> None:
        assert self.process is not None and self.process.stdin is not None
        marshal.dump(value, self.process.stdin)
        self.process.stdin.flush()

    def lines(self, text: str) -> Iterator[tuple[int, str]]:
        """The number of each line that matches, and its first characters."""
        soon_done = len(self.regex.pattern) * len(text) <= _SOON_DONE
        if self.process is None and soon_done and not self.can_be_slow:
            yield from line_search.matching_lines(self.regex, text, self.preview)
            return
        try:
            if self.process is None:
                self._start()
            assert self.process is not None and self.process.stdout is not None
            self._send(text)
            while (found := marshal.load(self.process.stdout)) is not None:
                if isinstance(found, str):
                    raise ToolError(found)
                yield found
        except (OSError, EOFError) as exc:  # the process has ended
            if time.monotonic() < self.until:
                raise ToolError("the search ended before it was done") from exc
            self.out_of_time = True

    def close(self) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.communicate()


class GrepTool(Tool):
    name = "grep"
    description = "Search file contents with a regular expression."
    parameters = _obj(
        ["pattern"],
        pattern=_str("Regular expression"),
        path=_str("File or folder (default: working directory)"),
        include=_str("Only files matching this glob, such as *.py"),
        ignore_case={"type": "boolean", "description": "Case-insensitive"},
    )
    limit = 100
    line_preview = 200  # characters of each matching line shown
    unsearched_listed = 5
    # The whole file is read into memory, so one given alone has a limit too.
    max_bytes_alone = 50 * 1024 * 1024
    path_kind = "file or folder"
    shows_state = True

    def adapt(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """Leave out max_results, which gpt-oss's own search takes (#175).

        The output is cut at the usual limit anyway.
        """
        args, renamed = super().adapt(args)
        if "max_results" not in args:
            return args, renamed
        adapted = {k: v for k, v in args.items() if k != "max_results"}
        note = "(grep has no max_results; its output is cut at the usual limit.)"
        return adapted, "\n".join(n for n in (renamed, note) if n)

    def found_nothing(self, args: dict[str, Any], result: str) -> bool:
        return result.startswith(NO_MATCHES)

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        try:
            regex = re.compile(
                str(args["pattern"]), re.IGNORECASE if args.get("ignore_case") else 0
            )
        except re.error as exc:
            raise ToolError(f"invalid regular expression: {exc}") from exc
        with contextlib.closing(_LineSearch(regex, self.line_preview)) as search:
            return self._search(args, ctx, search)

    def _search(
        self, args: dict[str, Any], ctx: ToolContext, search: _LineSearch
    ) -> str:
        root = ctx.resolve(str(args.get("path") or "."))
        if not root.exists():
            raise ctx.missing("file or folder", root)
        # Read as glob reads its pattern: fnmatch alone has no braces, and
        # *.{py,md} matched no file at all (#82). Nor did src/*.py, compared with
        # the file's name (#388).
        walk = _Walk(root)
        files: Iterable[Path] = walk
        if include := args.get("include"):
            files = _matching(walk, _patterns(str(include)), ctx)
        searched = 0
        unsearched: dict[tuple[str, str], list[str]] = {}
        name_of = ctx.names_in(root.parent if root.is_file() else root)
        more = "... (more matches not shown; narrow the search)"
        # In a folder search no file gets more than a quarter of the output:
        # one data file full of long matching lines would otherwise leave no
        # room for the source file the search was really for.
        share = ctx.output_limit // 4 if root.is_dir() else ctx.output_limit
        results: list[str] = []
        size = 0
        for file in files:
            # Files given after the walk are read in the same time (#426).
            if walk.is_over():
                walk.leave_out()
                break
            name = name_of(file)
            read = _text_of(
                file, self.max_bytes_alone if file == root else _SEARCHED_BYTES
            )
            if isinstance(read, _Unread):
                unsearched.setdefault(self._why(read, file), []).append(name)
                continue
            used = left_out = 0
            for number, line in search.lines(read[0]):
                entry = f"{name}:{number}: {line}"
                if left_out or (used and used + len(entry) > share):
                    left_out += 1
                    continue
                if results and size + len(entry) > ctx.output_limit:
                    return "\n".join([*results, more])
                results.append(entry)
                size += len(entry) + 1
                used += len(entry) + 1
                if len(results) >= self.limit:
                    return "\n".join([*results, more])
            if left_out:
                results.append(
                    f"{name}: ... {left_out} more matching lines in this file"
                )
                size += len(results[-1]) + 1
            if search.out_of_time:
                walk.note = (
                    f"{CUT_SHORT}, in {name}, where this pattern is too slow."
                    f"{_FOR_THE_MODEL} may still exist. To search the rest, give a "
                    "simpler pattern, with fewer * and +."
                )
                break
            searched += 1
        left = []
        for (why, instead), names in unsearched.items():
            # A photo beside the files that were searched is no news.
            if why != _Unread.BINARY.value or not searched:
                first = ", ".join(_first(names, self.unsearched_listed))
                left.append(f"Not searched, {why}: {first}.{instead}")
        if walk.note:
            left.append(walk.note)
        if results:
            return "\n".join([*results, *left])
        # Say what was searched: after a bare "No matches." Qwen3.5 ran the
        # same search again, and with this it tried another.
        nothing = f"{NO_MATCHES}{searched} file{'' if searched == 1 else 's'}."
        if (
            not args.get("ignore_case")
            and search.regex.pattern.lower() != search.regex.pattern.upper()
        ):
            nothing += (
                " The search is case-sensitive; set ignore_case to match other "
                "capitalisations."
            )
        return "\n".join([nothing, *left])

    def _why(self, unread: _Unread, file: Path) -> tuple[str, str]:
        """Why a file was not searched, and what to do instead, if anything."""
        if unread is _Unread.DOCUMENT:
            return unread.value, " To see its text, use read_file."
        if unread is not _Unread.TOO_LARGE:
            return unread.value, ""
        if file.stat().st_size > self.max_bytes_alone:
            return "over 50 MB", " To search one, use grep in bash."
        return "over 2 MB", " To search one, give it as path."


# ---------------------------------------------------------------------------
# Web
# ---------------------------------------------------------------------------


class _TextExtractor(HTMLParser):
    """A page's text, with its lines and table rows about as a browser shows them.

    White space, new lines and tabs are not written as they come. They wait for
    the next text, so an empty cell or block at the end leaves nothing behind.
    """

    SKIP = {"script", "style", "noscript", "svg"}
    # Every other tag ends a <head>, which a page may leave open (#390).
    HEAD = {"head", "title", "meta", "link", "base", "template"} | SKIP
    # Each of these starts a new line, so two in a row leave an empty one.
    BLOCK = {
        "p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd",
        "tr", "section", "article",
    }  # fmt: skip
    # These only end the line they stand in.
    GROUP = {
        "table", "caption", "pre", "ul", "ol", "dl", "hr", "form", "blockquote",
        "figcaption", "header", "footer", "nav", "main", "aside",
    }  # fmt: skip
    CELL = {"td", "th"}
    ROWS = {"thead", "tbody", "tfoot", "tr"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skipped = ""  # the tag whose contents are left out, and its depth
        self._depth = 0
        self._in_head = False
        self._pre = 0
        self._pre_starts = False
        # What waits for the next text: white space, the end of a line, tabs.
        self._space: list[str] = []
        self._line_ends = False
        self._tabs = 0
        # The place in the innermost table: "between" its cells, at the "start"
        # of one, in a "cell" with text, or "" for none. Then the same for the
        # tables around it.
        self._place = ""
        self._in_row = False
        self._row_from = 0  # how many parts there were when the row began
        self._around: list[tuple[str, bool, int]] = []
        self._first_cell = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skipped:
            self._depth += tag == self._skipped
            return
        self._in_head = tag == "head" or (self._in_head and tag in self.HEAD)
        if tag in self.SKIP or (self._in_head and tag in ("title", "template")):
            self._skipped = tag
            self._depth = 1
        elif tag in self.CELL:
            if not self._in_row:  # a page may leave out the <tr>
                self._start_row()
            self._end_cell("start")
            self._tabs += not self._first_cell
            self._first_cell = False
        elif tag in self.ROWS:
            if tag == "tr":
                self._start_row()
            else:
                self._end_cell("between")
                self._in_row = False
        elif tag == "table":
            self._line_ends = True
            self._around.append((self._place, self._in_row, self._row_from))
            self._place = "between"
            self._in_row = False
        elif tag == "br" and self._pre:
            self._write("\n")
        elif (tag in self.BLOCK or tag in self.GROUP) and self._place != "start":
            if tag in self.GROUP or self._pre:
                self._line_ends = True
            else:
                self._space.append("\n")
            if self._place == "between":
                self._place = ""
        if tag == "pre":
            self._pre += 1
            self._pre_starts = True

    def handle_endtag(self, tag: str) -> None:
        if self._skipped:
            self._depth -= tag == self._skipped
            if not self._depth:
                self._skipped = ""
            return
        if tag == "head":
            self._in_head = False
        elif tag in self.CELL or tag in self.ROWS:
            if self._place:
                self._end_cell("between")
            if tag in self.ROWS:
                self._in_row = False
        elif tag == "table":
            self._tabs = 0
            self._line_ends = True
            if self._around:
                around, self._in_row, self._row_from = self._around.pop()
                self._place = "cell" if around == "start" else around
                self._first_cell = False
            else:
                self._place = ""
        elif (tag in self.BLOCK or tag in self.GROUP) and self._place != "start":
            self._line_ends = True
        if tag == "pre" and self._pre:
            self._pre -= 1
            if self.parts:
                self.parts[-1] = self.parts[-1].rstrip("\n")

    def handle_data(self, data: str) -> None:
        if self._skipped:
            return
        if self._pre:
            if self._place == "between" and not data.strip():
                return  # a browser shows none between the cells, even here
            data = data.replace("\r\n", "\n")
            if self._pre_starts:  # HTML drops a new line right after the tag
                data = data.removeprefix("\n")
                self._pre_starts = False
            if data:
                self._write(data)
            return
        text = data.strip()
        if not text:
            self._wait(data)
            return
        self._wait(data[: len(data) - len(data.lstrip())])
        if self._place in ("start", "cell"):  # a row stays on one line
            text = text.replace("\n", " ")
        text = re.sub(r"[ \t\r\f\v]+", " ", text)
        self._write(re.sub(r"\n\s*\n+", "\n\n", text))
        self._wait(data[len(data.rstrip()) :])

    def _start_row(self) -> None:
        self._end_cell("between")
        self._tabs = 0
        self._first_cell = True
        self._space.append("\n")
        self._row_from = len(self.parts)
        self._in_row = True

    def _end_cell(self, place: str) -> None:
        """Go on to another place in a table, without what ends the cell's text."""
        if len(self.parts) > self._row_from:
            self._space.clear()
            self._line_ends = False
        self._place = place

    def _wait(self, space: str) -> None:
        if self._place == "cell":
            space = space.replace("\n", " ")
        if self._place not in ("between", "start"):
            self._space.append(space)

    def _write(self, text: str) -> None:
        if self._place not in ("start", "cell"):  # a cell after it isn't the first
            self._first_cell = False
        if self._place == "between":
            self._line_ends = True
        space = "".join(self._space)
        lines = min(space.count("\n"), 2) or int(self._line_ends)
        if not self.parts or (self._pre and self.parts[-1].endswith("\n")):
            lines, space = 0, ""
        if lines or self._tabs:
            space = "\n" * lines + "\t" * self._tabs
        else:
            space = re.sub(r"[ \t\r\f\v]+", " ", space)
        self.parts += [space, text]
        self._space.clear()
        self._line_ends = False
        self._tabs = 0
        self._place = "cell" if self._place in ("start", "cell") else ""

    def text(self) -> str:
        return "".join(self.parts).rstrip()


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return parser.text()


def _shows(text: str) -> bool:
    """Whether any of a text can be seen.

    White space can't, nor can control characters and invisible ones, such as
    a zero-width space or the mark that some files begin with (a BOM).
    """
    return any(c.isprintable() and not c.isspace() for c in text)


# Browsers read these encodings as the larger one that contains them, and pages
# that name them count on it: a "latin-1" page can have the quotes of cp1252.
_AS_BROWSERS_READ = {
    "ascii": "cp1252",
    "iso8859-1": "cp1252",
    "gb2312": "gbk",
    "shift_jis": "cp932",
    "euc_kr": "cp949",
}
# What Python can decode, but no page is in: names of sites, text in a program,
# and this computer's own encoding.
_FOR_NO_PAGE = {
    "charmap",
    "mbcs",
    "oem",
    "punycode",
    "raw-unicode-escape",
    "unicode-escape",
    "utf-7",
}


class _MetaCharsets(HTMLParser):
    """The encodings that a page's <meta> tags name, not those its text mentions."""

    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []
        # From <meta name="Content-Type" content="text/html; charset=...">, which
        # is wrong: http-equiv belongs there. For a page with no right tag.
        self.misnamed: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "meta":
            return
        # The first of two with the same name, as in a browser: without its closing
        # quote, a tag goes on into the next one and has that one's "content" too.
        given = {name: value or "" for name, value in reversed(attrs)}
        named = re.findall(r"[\w.:+-]+", given.get("charset", ""))
        if named:
            self.names.append(named[0])
            return
        content = given.get("content", "")
        found = re.search(r"charset\s*=\s*[\"']?\s*([\w.:+-]+)", content, re.I)
        if found and given.get("http-equiv", "").lower() == "content-type":
            self.names.append(found[1])
        elif found and content.lstrip().lower().startswith("text/html"):
            self.misnamed.append(found[1])


def _response_text(body: bytes, header: str | None, html: bool, cut: bool) -> str:
    """A response decoded as its header says, else as UTF-8 if it can be nothing
    else, else as its <meta> tag says. *cut*: it may end inside a character."""
    if body.startswith(codecs.BOM_UTF8):
        header = "utf-8"
    text = _decoded_as(header, body) if header else None
    if text is None:
        # Before the tag: some UTF-8 pages have an old tag, or mention an
        # encoding in a script, and text in another one is hardly ever valid.
        try:
            utf8 = codecs.getincrementaldecoder("utf-8")().decode(body, final=not cut)
        except UnicodeDecodeError:
            utf8 = ""
        if not utf8.isascii():
            text = utf8
        elif html:
            # The tag belongs in the first 1,024 bytes, but not every page has it there.
            tags = _MetaCharsets()
            start = body[:4096].decode("ascii", errors="replace")
            # Up to Python 3.13.3, "<![" can stop the parser with an AssertionError.
            # It can be a part of Japanese text, in ISO-2022-JP.
            tags.feed(start.replace("<![", " "))
            if names := tags.names or tags.misnamed:
                text = _decoded_as(names[0], body, tag=True)
    if text is None:
        text = body.decode("utf-8", errors="replace")
    return text.removeprefix("\ufeff")


def _decoded_as(name: str, body: bytes, tag: bool = False) -> str | None:
    """*body* in the encoding *name*, or None if that is none for text."""
    try:
        if tag and "a".encode(name) != b"a":
            return None  # the tag was found as ASCII, so UTF-16 is wrong
        codec = codecs.lookup(name).name
        if codec in _FOR_NO_PAGE:
            return None
        return body.decode(_AS_BROWSERS_READ.get(codec, codec), errors="replace")
    except (LookupError, UnicodeError):
        return None


def _pdf_start(body: bytes | bytearray, content_type: str) -> int | None:
    """Where the PDF in a response begins; None when it is no PDF.

    A few bytes can stand before it, such as a byte order mark or a warning from
    PHP. A page can write about "%PDF-", so they count only when the server names
    a PDF, or a file of no kind.
    """
    at = body.find(b"%PDF-", 0, 1024)
    kind = content_type.partition(";")[0].strip().lower()
    if at < 0 or (
        body[:at].strip()
        and kind not in ("application/pdf", "application/octet-stream")
    ):
        return None
    return at


def _fetched_pdf_text(url: str, pdf: bytearray) -> str:
    """The text of a PDF from *url*, read as read_file reads one (#390)."""
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder) / "fetched.pdf"
            path.write_bytes(pdf)
            try:
                return document_text(path)
            except DocumentError as error:
                raise _unread_pdf(str(error).replace(str(path), url)) from error
    except OSError as error:  # a full disk, or no folder for temporary files
        why = os.strerror(error.errno) if error.errno else "unknown error"
        raise _unread_pdf(
            f"{url} is a PDF, and it could not be saved to be read: {why}"
        ) from error


def _unread_pdf(why: str) -> ToolError:
    return ToolError(f"{why}. Tell the user so, and do not guess what the PDF says.")


# web_fetch stops reading a response after this many bytes, or once the
# download has taken this many seconds, and returns what it has (#81). Only
# about 6,000 characters reach the model, so a multi-gigabyte download used
# to fill memory for nothing, and a server that kept sending slowly never let
# the call return: the 30 s timeout is for each read, not the whole download.
# A PDF can be as large as one on the disk, since its index is at its end: none
# of it can be read from the start alone.
_FETCH_MAX_BYTES = 2_000_000
_FETCH_SECONDS = 60
_FETCH_LEFT_AFTER = 5  # seconds more, when nothing arrives that could end it
_FETCH_REDIRECTS = 20
_FETCH_PIECE = 65_536  # bytes unpacked at a time
# What is inside a page's <script> and <style> tags is not counted towards
# _FETCH_MAX_BYTES, so text after a long script is still reached (#452). No
# more than this is downloaded all the same.
_FETCH_MAX_DOWNLOAD = 10_000_000
_SKIPPED_OPEN = re.compile(rb"<(script|style)\b", re.IGNORECASE)
_SKIPPED_CLOSE = {
    b"script": re.compile(rb"</script\s*>", re.IGNORECASE),
    b"style": re.compile(rb"</style\s*>", re.IGNORECASE),
}
# A tag that is still open at the end of what has come may be the start of a
# <script> tag. After this many bytes with no ">", it is taken as text.
_OPEN_TAG_BYTES = 4096


class _CountedBytes:
    """How many bytes of an HTML page, read a piece at a time, count towards
    _FETCH_MAX_BYTES: all but what is inside <script> and <style> (#452).

    Each call goes on from where the last one stopped, so the whole page is
    looked at once. What is not yet known to be a tag's start counts."""

    def __init__(self) -> None:
        self.done = 0  # looked at up to here
        self.counted = 0  # of the bytes before done
        self.inside: bytes | None = None  # b"script" or b"style"

    def __call__(self, body: bytearray) -> int:
        while True:
            if self.inside is None:
                # Not one pattern for the whole tag: on "<script <script <script"
                # that takes the square of the length.
                tag = _SKIPPED_OPEN.search(body, self.done)
                end = body.find(b">", tag.end()) + 1 if tag else 0
                if tag is None or not end:
                    break
                self.counted += end - self.done
                self.done, self.inside = end, tag[1].lower()
            else:
                found = _SKIPPED_CLOSE[self.inside].search(body, self.done)
                if found is None:
                    # Its end tag may have come in part.
                    self.done = max(self.done, len(body) - 16)
                    return self.counted
                self.done, self.inside = found.start(), None
        start = tag.start() if tag else body.rfind(b"<", self.done)
        if start == -1 or b">" in body[start:] or len(body) - start > _OPEN_TAG_BYTES:
            start = len(body)
        self.counted += start - self.done
        self.done = start
        return self.counted + len(body) - self.done


@dataclass
class _Fetched:
    """What has arrived of a web page so far."""

    response: httpx.Response | None = None  # the page's own, not a redirect
    body: bytearray = field(default_factory=bytearray)
    stopped: str = ""  # why the rest of the body was not read
    asked: httpx.Request | None = None  # the last one: the page's, or a redirect's
    redirected: bool = False
    error: Exception | None = None
    connections: list[Any] = field(default_factory=list)
    left: threading.Event = field(default_factory=threading.Event)  # nobody waits


def _fetch(url: str, transport: httpx.BaseTransport | None) -> _Fetched:
    """Get *url*, in a thread that is left behind when the time is up.

    httpx only limits the time of each read. So a server that sends a little
    now and then, before its reply begins or in it, could hold Hearth up.
    """
    got = _Fetched()
    deadline = time.monotonic() + _FETCH_SECONDS

    def watch(event: str, info: dict[str, Any]) -> None:  # httpcore tells each step
        if event.endswith((".connect_tcp.complete", ".start_tls.complete")):
            got.connections.append(info["return_value"])
        # Not from the clean-up, "response_closed": Python would print the error.
        if got.left.is_set() and event.endswith(".started") and "closed" not in event:
            raise httpx.ReadError("nobody waits for it any more")

    try:
        client = httpx.Client(
            timeout=30,
            transport=transport,
            headers={
                "User-Agent": "hearth-assistant/0.2",
                "Accept-Encoding": "gzip, deflate",
            },
        )
        request = client.build_request("GET", url, extensions={"trace": watch})
    except httpx.InvalidURL as exc:  # also the address of a proxy
        raise ToolError(f"could not fetch {url}: {exc}") from exc
    thread = threading.Thread(
        target=_fetch_into,
        args=(got, client, request, deadline),
        name="web_fetch",
        daemon=True,
    )
    try:
        thread.start()
        # In short waits, because Ctrl+C can't end a long one on Windows.
        while thread.is_alive() and time.monotonic() < deadline + _FETCH_LEFT_AFTER:
            thread.join(0.2)
        if not thread.is_alive():
            return got
        if got.response is None:
            why = f"the server did not answer within {_FETCH_SECONDS} seconds"
            raise ToolError(f"could not fetch {url}: {why}")
        why = f"stopped reading after {_FETCH_SECONDS} seconds"
        return _Fetched(got.response, got.body, why)
    finally:
        got.left.set()
        # Only the thread closes its connection. Closed here, the number of the
        # connection would go to the next one Hearth opens, and a read that still
        # waits would take the data of that one. Shut down, no more data comes in, and
        # the read ends at once. On Windows, and in a TLS handshake, it ends when its
        # own 30 seconds are over.
        for connection in got.connections:
            with contextlib.suppress(OSError):  # closed, or taken over by TLS
                connection.get_extra_info("socket").shutdown(socket.SHUT_RDWR)


def _fetch_into(
    got: _Fetched, client: httpx.Client, request: httpx.Request, deadline: float
) -> None:
    try:
        with client:
            # httpx would read what comes with a redirect to its end, with no limit.
            for _ in range(_FETCH_REDIRECTS + 1):
                got.asked = request
                reply = client.send(request, stream=True)
                with contextlib.closing(reply) as response:
                    if response.next_request is None:
                        got.response = response
                        if response.status_code < 400:
                            _read_body(got, response, deadline)
                        return
                    request = response.next_request
                    client.auth = httpx.Auth()  # not a login that the redirect names
                    got.redirected = True
            raise ToolError("it redirects too many times")
    except Exception as exc:  # noqa: BLE001 - told outside the thread
        got.error = exc
    finally:
        # One that was ready only after Hearth had left is not the client's yet.
        for connection in got.connections:
            connection.close()


def _read_body(got: _Fetched, response: httpx.Response, deadline: float) -> None:
    # Read the body a piece at a time, so a huge or endless one is cut off
    # rather than read whole (#81).
    content_type = response.headers.get("content-type", "")
    counted = _CountedBytes() if "html" in content_type else len
    for piece in _unpacked(response):
        if got.left.is_set():  # what has arrived can still be read after a shutdown
            return
        got.body += piece
        keep: int | None = None
        if _pdf_start(got.body, content_type) is not None:
            # A PDF counts whole, up to what read_file takes.
            if len(got.body) >= MAX_DOCUMENT_BYTES:
                keep = MAX_DOCUMENT_BYTES
        else:
            over = counted(got.body) - _FETCH_MAX_BYTES
            if over >= 0 or len(got.body) >= _FETCH_MAX_DOWNLOAD:
                # What is over the limit is at the end, as text.
                keep = min(len(got.body) - over, _FETCH_MAX_DOWNLOAD)
        if keep is not None:
            del got.body[keep:]
            got.stopped = f"stopped reading after {len(got.body):,} bytes"
            return
        if time.monotonic() > deadline:
            got.stopped = f"stopped reading after {_FETCH_SECONDS} seconds"
            return


def _unpacked(response: httpx.Response) -> Iterator[bytes]:
    """The body, in pieces that can be empty.

    httpx unpacks all that has arrived in one go: 2 KB that were packed twice can
    hold gigabytes. It also keeps whatever comes after the end of the packed data.
    """
    assert isinstance(response.stream, httpx.SyncByteStream)
    named = response.headers.get_list("content-encoding", split_commas=True)
    packed = [name for name in map(str.lower, named) if name in _PACKED]
    if not packed:
        yield from response.stream
        return
    if packed not in (["gzip"], ["deflate"]):
        raise ToolError("it is compressed in a way that web_fetch does not read")
    gzip = packed == ["gzip"]
    unpacker = zlib.decompressobj(zlib.MAX_WBITS | (16 if gzip else 0))
    begun = False
    for piece in response.stream:
        while True:
            try:
                out = unpacker.decompress(piece, _FETCH_PIECE)
            except zlib.error:
                if gzip or begun:
                    raise
                # "deflate" should have a header, but some servers leave it out.
                unpacker, begun = zlib.decompressobj(-zlib.MAX_WBITS), True
                continue
            begun = True
            yield out
            if unpacker.eof:
                return
            piece = unpacker.unconsumed_tail
            if not piece:
                break
    yield unpacker.flush()


_PACKED = ("gzip", "deflate", "br", "zstd")  # the names that a server may use


def _why_not_fetched(got: _Fetched) -> str:
    """Why a request failed, in Hearth's words: httpx quotes what the server sent,
    and an error is not marked as text that someone else wrote."""
    error, said = got.error, str(got.error)
    if isinstance(error, ToolError):
        return said
    if isinstance(error, httpx.TimeoutException):
        return "the server took too long to answer"
    if isinstance(error, httpx.UnsupportedProtocol):
        if got.redirected:
            return "it redirects to an address that is not http or https"
        return "the address names no server"
    if isinstance(error, httpx.ProxyError):  # "407 Proxy Authentication Required"
        status = re.match(r"\d{3}\b", said)
        return f"the proxy answered {status[0]}" if status else "the proxy failed"
    if isinstance(error, httpx.NetworkError):  # what the operating system says
        host = got.asked.url.raw_host.decode("ascii", "replace") if got.asked else ""
        return said.replace(f"'{host}'", "the server") or type(error).__name__
    if "disconnected" in said or "closed connection" in said:
        return "the server closed the connection too early"
    if isinstance(error, zlib.error):
        return "its data is damaged"
    if isinstance(error, httpx.InvalidURL | UnicodeError):  # also in a redirect
        return "the address or the server's answer is not valid"
    if isinstance(error, httpx.RemoteProtocolError):
        return "the server's answer is not valid"
    return f"the request failed ({type(error).__name__})"


class WebFetchTool(Tool):
    name = "web_fetch"
    description = "Download a web page and return its text."
    parameters = _obj(["url"], url=_str("http or https URL"))
    default_kind = "network"
    outside_text = True

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        url = str(args["url"])
        if not url.startswith(("http://", "https://")):
            raise ToolError("only http and https URLs can be fetched")
        got = _fetch(url, ctx.http_transport)
        if got.response is None or got.error:
            raise ToolError(
                f"could not fetch {url}: {_why_not_fetched(got)}"
            ) from got.error
        response, body, stopped = got.response, got.body, got.stopped
        if response.status_code >= 400:
            raise ToolError(f"{url} returned HTTP {response.status_code}")
        content_type = response.headers.get("content-type", "")
        html = "html" in content_type
        if (at := _pdf_start(body, content_type)) is not None:
            if stopped:
                raise _unread_pdf(
                    f"{url} is a PDF, and a part of one can't be read ({stopped})"
                )
            # pypdf can fail on what stands before it, even on blank lines.
            text = _fetched_pdf_text(url, body[at:])
            return truncate(f"[{response.url}]\n{text}", ctx.output_limit)
        raw = _response_text(
            bytes(body), response.charset_encoding, html, cut=bool(stopped)
        )
        text = html_to_text(raw) if html else raw
        if not _shows(text):
            # Given the address alone, the model made up what the page said
            # (#452). This is an error, not a result: a result is marked as
            # text someone else wrote, which the model is told not to act on.
            # So nothing the site chose is in it, such as where it redirects.
            if stopped:
                why = stopped
            elif not _shows(raw):
                why = "the response was blank"
            else:
                why = "some pages only show their text in a browser"
            raise ToolError(
                f"found no text at {url} ({why}). Tell the user so, and do not "
                "guess what the page says."
            )
        if stopped:
            text = f"{text}\n[{stopped}]"
        return truncate(f"[{response.url}]\n{text}", ctx.output_limit)


# What web_search sends a search backend, and what it shows the model of the
# answer: the top results only, each in three short lines, so the whole list
# stays well under tool_output_chars. The model then fetches the one it wants.
_SEARCH_RESULTS = 8
_SNIPPET_CHARS = 160
_SEARCH_SECONDS = 30
NO_RESULTS = "No results for "


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


class SearchBackend(ABC):
    """A service web_search sends its query to (#163).

    The tool the model sees stays the same whichever backend answers, so
    another one (a keyed API, say) can be added behind it.
    """

    @abstractmethod
    def where(self) -> str:
        """Where a query goes, for the permission prompt."""

    @abstractmethod
    def search(self, query: str, client: httpx.Client) -> list[SearchResult]:
        """The results for query, best first. Raises ToolError on failure."""


class SearxngBackend(SearchBackend):
    """A SearXNG instance, through its JSON API (/search?q=...&format=json)."""

    def __init__(self, url: str) -> None:
        self.url = url

    def where(self) -> str:
        try:
            place = httpx.URL(self.url).netloc.decode()
        except httpx.InvalidURL:
            place = self.url
        return (
            f"SearXNG at {place}, which passes it on to search engines such as "
            "Google and Bing"
        )

    def search(self, query: str, client: httpx.Client) -> list[SearchResult]:
        response = client.get(
            f"{self.url}/search",
            params={"q": query, "format": "json"},
            headers={"Accept": "application/json"},
        )
        if response.status_code == 403:
            # What SearXNG answers when JSON is not among its formats.
            raise ToolError(
                f"SearXNG at {self.url} refused a JSON search (HTTP 403). Tell "
                "the user to add json to search: formats: in its settings.yml "
                "and restart it."
            )
        if response.status_code >= 400:
            raise ToolError(
                f"SearXNG at {self.url} returned HTTP {response.status_code}"
            )
        try:
            found = response.json().get("results", [])
        except (ValueError, AttributeError) as exc:
            raise ToolError(f"SearXNG at {self.url} did not answer with JSON") from exc
        results = []
        for item in found if isinstance(found, list) else []:
            if not isinstance(item, dict) or not isinstance(item.get("url"), str):
                continue
            results.append(
                SearchResult(
                    title=str(item.get("title") or ""),
                    url=item["url"],
                    snippet=str(item.get("content") or ""),
                )
            )
        return results


def search_backend(url: str | None) -> SearchBackend | None:
    """The backend for HEARTH_SEARCH_URL, or None when it is not set."""
    return SearxngBackend(normalize_search_url(url)) if url else None


def _one_line(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Search the web for pages. Returns titles, URLs and snippets; read one "
        "with web_fetch. The query leaves this computer."
    )
    parameters = _obj(["query"], query=_str("what to search for"))
    default_kind = "network"

    def __init__(self, backend: SearchBackend) -> None:
        self.backend = backend

    def confirm_note(self, args: dict[str, Any], cwd: Path | None = None) -> str:
        return f"The query goes to {self.backend.where()}."

    def found_nothing(self, args: dict[str, Any], result: str) -> bool:
        return result.startswith(NO_RESULTS)

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        query = " ".join(str(args["query"]).split())
        if not query:
            raise ToolError("give a query to search for")
        try:
            with httpx.Client(
                follow_redirects=True,
                timeout=_SEARCH_SECONDS,
                transport=ctx.http_transport,
                headers={"User-Agent": "hearth-assistant/0.2"},
            ) as client:
                found = self.backend.search(query, client)
        except httpx.InvalidURL as exc:
            raise ToolError(
                f"could not search: HEARTH_SEARCH_URL is not a usable URL ({exc})"
            ) from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"could not search: {exc}") from exc
        lines: list[str] = []
        seen: set[str] = set()
        for result in found:
            if result.url in seen or not result.url.startswith(("http://", "https://")):
                continue
            seen.add(result.url)
            number = len(seen)
            lines.append(f"{number}. {_one_line(result.title, 100) or result.url}")
            lines.append(f"   {result.url}")
            if snippet := _one_line(result.snippet, _SNIPPET_CHARS):
                lines.append(f"   {snippet}")
            if number == _SEARCH_RESULTS:
                break
        if not lines:
            return f"{NO_RESULTS}{json.dumps(query)}. Try other words."
        lines.append("(Read a page with web_fetch and its URL.)")
        return truncate("\n".join(lines), ctx.output_limit)


# ---------------------------------------------------------------------------
# Planning and memory
# ---------------------------------------------------------------------------


class TodoTool(Tool):
    name = "todo_write"
    description = (
        "Keep a checklist for multi-step work. Send the whole list each time; "
        "status is pending, in_progress or done."
    )
    parameters = _obj(
        ["todos"],
        todos={
            "type": "array",
            "items": _obj(
                ["content", "status"],
                content=_str("The task"),
                status={"type": "string", "enum": ["pending", "in_progress", "done"]},
            ),
        },
    )

    def summary(self, args: dict[str, Any]) -> str:
        todos = args.get("todos")
        # A model can send anything here; `run` tells it what is wrong.
        return f"{len(todos)} items" if isinstance(todos, list) else ""

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        todos = args.get("todos")
        if not isinstance(todos, list):
            raise ToolError("todos must be a list")
        ctx.todos = [
            {
                "content": str(t.get("content", "")),
                "status": str(t.get("status", "pending")),
            }
            for t in todos
            if isinstance(t, dict)
        ]
        return format_todos(ctx.todos)


def format_todos(todos: list[dict[str, str]]) -> str:
    if not todos:
        return "(no todos)"
    marks = {"done": "[x]", "in_progress": "[>]"}
    return "\n".join(f"{marks.get(t['status'], '[ ]')} {t['content']}" for t in todos)


# How a line of remember's or forget's result about a fact taken out begins.
FORGOT = "Forgot: "


class RememberTool(Tool):
    name = "remember"
    description = (
        "Save a lasting fact about the user or their preferences, to recall in "
        "future sessions. Only for things worth knowing next time."
    )
    parameters = _obj(
        ["fact"],
        fact=_str("The fact, in one sentence"),
        # Told only that it corrects, Qwen3.5 named facts that were still
        # true: Luna for "I also have a cat named Milo", and a Python fact
        # for "I'm a backend developer who mostly writes Go" (#229).
        replaces=_str(
            "An old fact that this one makes untrue. Never a fact that is still true."
        ),
    )
    default_kind = "memory"

    # The fact that the call being checked takes out, to show in the question.
    _takes_out = ""

    def repair(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[dict[str, Any], str]:
        self._takes_out = ""
        facts = memory.read_facts(ctx.memory_path)
        _, found, goes = self._corrects(facts, args, ctx)
        if goes:
            self._takes_out = _shown_facts(facts, found)
        return args, ""

    def confirm_note(self, args: dict[str, Any], cwd: Path | None = None) -> str:
        return f"This replaces: {self._takes_out}" if self._takes_out else ""

    @staticmethod
    def _corrects(
        facts: list[str], args: dict[str, Any], ctx: ToolContext
    ) -> tuple[list[int], list[int], bool]:
        """The facts that say the new one already, those that replaces names,
        and whether these go: if they are one fact, about what the new one is."""
        fact = " ".join(str(args.get("fact") or "").split())
        # Small models save the same preference again in a later session, and
        # each copy pushes an older fact out of the prompt. They also save it
        # again in other words, in the same turn (#225). Not a fact that a
        # forget beside this call takes out: the two would leave neither.
        forgotten = _taken_out(facts, ctx, ("forget",))
        already = [i for i in memory.known(facts, fact) if i not in forgotten]
        replaces = " ".join(str(args.get("replaces") or "").split())
        # A fact does not replace itself: saved already, it would be lost.
        found = [i for i in memory.find(facts, replaces) if i not in already]
        one = bool(found) and memory.same(facts, found)
        return already, found, one and _replaceable(facts[found[0]], fact)

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        """Add the fact, and take out the one it corrects.

        Without replaces, a correction could only be added beside the fact it
        corrected ("I use npm", then "I use pnpm"), and the model had to guess
        on every step which of the two held (#164). The new fact is saved
        whether or not the old one is found: the result says which.

        The old fact goes only if it is about what the new one is about
        (_replaceable). Told that replaces is never for a fact that is still
        true, Qwen3.5 still named "Uses Python for data analysis" in 3 of 10
        ways of saying "I'm a backend developer who mostly writes Go", and a
        fact taken out can't be got back. A fact kept that the new one makes
        untrue costs a forget: the result asks for one (#229).
        """
        fact = " ".join(str(args["fact"]).split())
        if not fact:
            raise ToolError("fact is empty")
        facts = memory.read_facts(ctx.memory_path)
        already, found, goes = self._corrects(facts, args, ctx)
        replaces = " ".join(str(args.get("replaces") or "").split())
        gone: list[str] = []
        kept = ""
        if not goes and found and memory.same(facts, found):
            kept = memory.text_of(facts[found[0]])
        if already:
            if goes:
                gone = _forget(ctx.memory_path, found)
            result = [f"Already remembered: {memory.shown(facts[already[0]])}"]
        else:
            today = f"{datetime.now():%Y-%m-%d}"
            with _changing(ctx.memory_path):
                gone = memory.add(ctx.memory_path, fact, today, found if goes else ())
            result = [f"Remembered: {fact}"]
        result += [f"{FORGOT}{memory.shown(old)}" for old in gone]
        if kept:
            result.append(
                f'Not replaced: "{kept}" may be about something else, so it stays '
                "in your memory beside the new fact. If both can be true, leave it. "
                "If the new fact makes it untrue, call forget with that text."
            )
        elif replaces and not gone:
            which = _which_fact(facts, found, replaces, apart_from=already)
            result.append(f"Nothing was replaced: {which}")
        elif not replaces and not already:
            result += _older_facts(facts, fact, ctx)
        return "\n".join(result)


def _older_facts(facts: list[str], fact: str, ctx: ToolContext) -> list[str]:
    """Name the saved facts that the new one may correct, if any is like it.

    Told "I've moved from npm to pnpm", Qwen3.5 saved the new fact beside the
    old one, without replaces (#186). It acts on a hint in a tool's result
    (#178), so this is one; better none than one that points at an unrelated
    fact, which the model may then remove (#219).

    The words matter. Told only that the old fact "may say otherwise", with
    replaces or forget to choose from, Qwen3.5 took it out in 2 of the 4
    corrections where the hint fired. Told also that both stay in its memory
    unless it is removed, and to call forget, it took it out in all 4: the
    points this wording was chosen on (#219).

    It also took out a fact that was still true. Told that "Uses a MacBook Pro
    for work" might say otherwise than "User prefers the keyboard on their
    MacBook Pro", and to call forget if the new one corrected it, it called
    the old fact redundant and took it out. So the hint asks whether the new
    fact makes the old one untrue, and says to leave it if both are (#229).
    """
    going = _taken_out(facts, ctx)
    texts = [memory.text_of(facts[i]) for i in memory.alike(facts, fact, 2, going)]
    quoted = " and ".join(f'"{text}"' for text in texts)
    if len(texts) == 1:
        return [
            f"An older fact is still saved and may say otherwise: {quoted}. Unless "
            "it is removed, both stay in your memory. If the new one makes it "
            "untrue, call forget with that text. If both are true, leave it."
        ]
    if texts:
        return [
            f"Older facts are still saved and may say otherwise: {quoted}. Unless "
            "they are removed, all stay in your memory. If the new one makes any "
            "of them untrue, call forget with the text of each it makes untrue. "
            "Leave those that are still true."
        ]
    return []


def _taken_out(
    facts: list[str], ctx: ToolContext, by: Sequence[str] = ("forget", "remember")
) -> set[int]:
    """The facts that a call of the reply being run takes out, or has.

    A forget takes out the one fact its text names, and so does a remember's
    replaces, if that fact is about the remembered one. by: the tools whose
    calls count.
    """
    going: set[int] = set()
    for name, args in ctx.reply_calls:
        key = {"forget": "fact", "remember": "replaces"}.get(name)
        text = " ".join(str(args.get(key) or "").split()) if name in by and key else ""
        found = memory.find(facts, text)
        if not found or not memory.same(facts, found):
            continue
        new = " ".join(str(args.get("fact") or "").split())
        if name == "forget" or _replaceable(facts[found[0]], new):
            going.update(found)
    return going


def _replaceable(old: str, fact: str) -> bool:
    """Whether remember may take out old for fact, named as its replaces.

    Only a fact about what fact is about: memory.alike's, or one that says
    the same. "Backend developer who mostly writes Go" is about "Works as a
    backend developer", not "Uses Python for data analysis" (#229).
    """
    return bool(memory.known([old], fact) or memory.alike([old], fact))


def _shown_facts(facts: list[str], numbers: list[int]) -> str:
    """A fact with each of its copies, for the question."""
    return "; ".join(memory.shown(facts[i]) for i in numbers)


class ForgetTool(Tool):
    name = "forget"
    description = "Remove a remembered fact that is wrong or no longer true."
    parameters = _obj(["fact"], fact=_str("Text of the fact to remove"))
    default_kind = "memory"

    # The fact that the call being checked takes out, to show in the question.
    _takes_out = ""

    def repair(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[dict[str, Any], str]:
        self._takes_out = ""
        facts = memory.read_facts(ctx.memory_path)
        found = memory.find(facts, str(args.get("fact") or ""))
        if found and memory.same(facts, found):
            self._takes_out = _shown_facts(facts, found)
        return args, ""

    def confirm_note(self, args: dict[str, Any], cwd: Path | None = None) -> str:
        return f"This fact: {self._takes_out}" if self._takes_out else ""

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        text = " ".join(str(args["fact"]).split())
        if not text:
            raise ToolError("fact is empty")
        facts = memory.read_facts(ctx.memory_path)
        if not facts:
            raise ToolError("nothing is remembered, so there is nothing to forget")
        found = memory.find(facts, text)
        if not found or not memory.same(facts, found):
            raise ToolError(_which_fact(facts, found, text))
        gone = _forget(ctx.memory_path, found)
        return "\n".join(f"{FORGOT}{memory.shown(old)}" for old in gone)


def shown_lines(tool: str, lines: list[str]) -> list[str]:
    """Which lines of a tool's result to show the user when it ends.

    The first line, and for remember and forget each fact taken out. A fact
    taken out can't be got back, and the model may take out one that is
    still true: "I also have a cat named Milo" took out Luna. Folded into
    "(+1 lines)", only the model's reply could tell the user (#229). For
    remind, where it will show, for the same reason (#397).

    And for glob and grep, that the search was cut short: "No files matched."
    alone looks as if every folder had been searched (#466).
    """
    shown = lines[:1]
    if tool in (RememberTool.name, ForgetTool.name):
        shown += [line for line in lines[1:] if line.startswith(FORGOT)]
    elif tool in (GlobTool.name, GrepTool.name):
        shown += [
            line.partition(_FOR_THE_MODEL)[0]
            for line in lines[1:]
            if line.startswith(CUT_SHORT)
        ]
    elif tool == RemindTool.name:
        shown += [line for line in lines[1:] if line == WHERE_IT_SHOWS]
    return shown


def _forget(path: Path, numbers: list[int]) -> list[str]:
    with _changing(path):
        return memory.remove(path, numbers)


@contextlib.contextmanager
def _changing(path: Path) -> Iterator[None]:
    """Tell the model why the file of facts was not changed."""
    try:
        yield
    except memory.NotUtf8 as exc:
        raise ToolError(str(exc)) from exc
    except OSError as exc:
        raise ToolError(f"could not write {path}: {exc.strerror or exc}") from exc


def _list_facts(facts: list[str], numbers: list[int], most: int = 10) -> str:
    listed = [f"- {memory.shown(facts[i])}" for i in numbers[:most]]
    if len(numbers) > most:
        listed.append(f"... and {len(numbers) - most} more")
    return "\n".join(listed)


def _which_fact(
    facts: list[str], found: list[int], text: str, apart_from: Sequence[int] = ()
) -> str:
    """Why text names no one fact, with the facts it may mean.

    found: the facts that hold the text, when they are several. When none
    does, the facts most like it are listed, if any is like it at all.
    apart_from: facts that were not looked at, and are not offered.
    """
    if found:
        head = f"{len(found)} remembered facts match {text}"
    else:
        head = f"no {'other ' if apart_from else ''}remembered fact matches {text}"
        found = [i for i in memory.closest(facts, text) if i not in apart_from]
        if not found:
            return head
        head += ". The closest"
    return (
        f"{head}:\n{_list_facts(facts, found)}\n"
        "Call forget with the text of the one you mean."
    )


# ---------------------------------------------------------------------------
# Reminders
# ---------------------------------------------------------------------------

# Without the watcher, a reminder set in VS Code or with hearth -p came due and
# nothing said so (#397). In VS Code a line of a result is cut at 110 characters.
WHERE_IT_SHOWS = (
    "Once due, it shows in the next hearth chat in a terminal, or below "
    "hearth-agent's next reply in VS Code."
)


class RemindTool(Tool):
    name = "remind"
    description = (
        "Set a reminder or a timer. Hearth shows it when it is due, in a session "
        "or as a desktop notification. Give `when` in the user's own words, "
        "such as 'in 20 minutes', 'at 15:00', 'tomorrow 9am', 'friday 14:30' or "
        "'every weekday at 9': Hearth works out the time. Do not work out a time "
        "yourself."
    )
    parameters = _obj(
        ["when", "text"],
        when=_str("When, in the user's words: 'in 20 minutes', 'tomorrow 9am'"),
        text=_str("What to remind the user of"),
    )
    default_kind = "memory"

    def summary(self, args: dict[str, Any]) -> str:
        return f"{args.get('when', '')}: {args.get('text', '')}"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        when = without_controls(str(args["when"]))
        text = without_controls(str(args["text"]))
        if not text:
            raise ToolError("text is empty: say what to remind the user of")
        at = reminders.now()
        try:
            repeat = reminders.parse_repeat(when)
            if repeat:
                due = repeat.after(at, reminders.zone())
            else:
                due = reminders.parse_when(when, at, reminders.zone())
            made = reminders.add(ctx.reminders_file, text, due, when, at, repeat)
        except reminders.TimeError as exc:
            raise ToolError(str(exc)) from exc
        except reminders.ReminderFileError as exc:
            raise ToolError(str(exc)) from exc
        first = f"{reminders.describe(due)} ({reminders.until(due, at)})"
        if repeat:
            first = f"{repeat}, first on {first}"
        answer = f"Reminder {made.id} set for {first}: {text}"
        if repeat and repeat.day_after:
            answer += (
                "\nThat is the day after the one named, because an evening or a "
                "night goes on after midnight. Tell the user so."
            )
        home = ctx.reminders_file.parent
        if ctx.no_terminal_chat and not reminders.watcher_running(home, at):
            answer += f"\n{WHERE_IT_SHOWS}"
        return answer


class RemindersTool(Tool):
    name = "reminders"
    description = (
        "List the reminders that are set. With cancel, remove the reminder "
        "with that number."
    )
    parameters = _obj([], cancel=_int("The number of a reminder to remove"))
    # The reminder that the call being checked cancels, to show in the question.
    _cancels = ""

    def repair(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[dict[str, Any], str]:
        self._cancels = ""
        with contextlib.suppress(reminders.ReminderFileError, OSError, ValueError):
            number = self._number(args.get("cancel"))
            for reminder in reminders.pending(ctx.reminders_file):
                if reminder.id == number:
                    self._cancels = f"{reminder.text}{repeats(reminder)}"
        return args, ""

    @staticmethod
    def _number(cancel: Any) -> int:
        """The reminder's number, as `3`, `"#3"` or `"03"`. ValueError if none."""
        return int(str(cancel).strip().lstrip("#"))

    def confirm_note(self, args: dict[str, Any], cwd: Path | None = None) -> str:
        return f"This reminder: {self._cancels}" if self._cancels else ""

    def kind(self, args: dict[str, Any]) -> Kind:
        return "memory" if args.get("cancel") not in (None, "") else "read"

    def summary(self, args: dict[str, Any]) -> str:
        cancel = args.get("cancel")
        return f"cancel {cancel}" if cancel not in (None, "") else ""

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        path = ctx.reminders_file
        cancel = args.get("cancel")
        try:
            if cancel in (None, ""):
                return list_reminders(reminders.pending(path), reminders.now())
            try:
                number = self._number(cancel)
            except ValueError:
                raise ToolError(
                    f"cancel takes a reminder's number, not {cancel!r}"
                ) from None
            gone = reminders.cancel(path, number)
            if gone is None:
                left = reminders.pending(path)
                raise ToolError(
                    f"there is no reminder {number}. "
                    + list_reminders(left, reminders.now())
                )
        except reminders.ReminderFileError as exc:
            raise ToolError(str(exc)) from exc
        return f"Cancelled reminder {gone.id}{repeats(gone)}: {gone.text}"


def repeats(reminder: reminders.Reminder) -> str:
    """, every weekday at 09:00, after a reminder's number or time; empty for
    one that comes once."""
    if reminder.unread_repeat:
        return ", with a repeat this version of Hearth cannot read"
    return f", {reminder.repeat}" if reminder.repeat else ""


def list_reminders(found: list[reminders.Reminder], at: datetime) -> str:
    if not found:
        return "No reminders are set."
    lines = ["Reminders:"]
    for r in found:
        wait = reminders.until(r.due, at) if r.next_show() else "shown"
        lines.append(
            f"{r.id}. {reminders.describe(r.due)} ({wait}){repeats(r)}: {r.text}"
        )
    return "\n".join(lines)


class ViewImageTool(Tool):
    """Look again at an image from earlier in the conversation, for a model
    that reads each in a request of its own (images.READ_APART).

    The conversation has only what the model read in it, for the message it
    came with. Asked more, Qwen3.5-4B-NPU said that it could not see
    images (#306). Not in DEFAULT_TOOLS: the agent offers it while there is
    such an image (Agent._offer_view_image).
    """

    name = "view_image"
    description = (
        "Look at an image the user attached to this conversation, and get what "
        "it shows. This is how you see images: use it for anything about an "
        "image that is not already in the conversation."
    )
    parameters = _obj(
        ["image", "question"],
        image=_str("The image's name, as in its [image: ...] note, such as image 1"),
        question=_str("What to look for, in full"),
    )

    def __init__(self, look: Callable[[str, str], str]) -> None:
        self._look = look

    def summary(self, args: dict[str, Any]) -> str:
        return f"{args.get('image', '')}: {args.get('question', '')}"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        seen = self._look(str(args["image"]), str(args["question"]))
        return truncate(seen, ctx.output_limit)


DEFAULT_TOOLS: tuple[Callable[[], Tool], ...] = (
    BashTool,
    ReadFileTool,
    WriteFileTool,
    EditFileTool,
    ReplaceInFilesTool,
    GlobTool,
    GrepTool,
    WebFetchTool,
    TodoTool,
    RememberTool,
    ForgetTool,
    RemindTool,
    RemindersTool,
)


def default_tools(search_url: str | None = None) -> dict[str, Tool]:
    """The tools to offer. web_search only with a search backend set (#163):
    without one it would only fail, and its schema costs tokens on every step.
    """
    backend = search_backend(search_url)
    tools: dict[str, Tool] = {}
    for factory in DEFAULT_TOOLS:
        tool = factory()
        tools[tool.name] = tool
        if tool.name == "web_fetch" and backend:
            tools["web_search"] = WebSearchTool(backend)
    return tools
