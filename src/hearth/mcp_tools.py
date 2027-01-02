"""Tools from MCP servers, as Hearth's agent sees them (#159).

Nothing here needs the `mcp` extra: the bridge in `mcp_client` makes these
from what each server lists, and runs their calls.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .llm import read_text_value
from .tools import Kind, Tool, ToolContext, ToolError, truncate

# OpenAI-style function names: letters, digits, _ and -, at most 64 of them.
NAME_LIMIT = 64
_NOT_IN_NAME = re.compile(r"[^A-Za-z0-9_-]")
# A word of a tool's name: update-calendar-event, GetLiveContext, get_event.
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+")
_SAME_WORD = {"email": "mail", "emails": "mails"}
# How a plural ends, and its singular: events, branches, repositories.
_PLURALS = (("s", ""), ("es", ""), ("ies", "y"))


class CallError(ToolError):
    """A failed call to a server's tool, told in Hearth's own words. Any other
    ToolError of a call can hold the server's.

    may_have_run: the server got the call, or may still get it, and what came of
    it is not known. quoted: an error that can hold the server's words, which comes
    after the text."""

    def __init__(self, text: str, may_have_run: bool = False, quoted: str = "") -> None:
        super().__init__(text + quoted)
        self.may_have_run = may_have_run
        self.quoted = quoted


class StartedError(ToolError):
    """The error of a call that the server had said it was still working on, as it
    came: the tool was started, and may have run."""


class McpHost(Protocol):
    """What runs a call: the bridge, or a stand-in in the tests."""

    def call_tool(self, server: str, tool: str, args: dict[str, Any]) -> str:
        """Run one of a server's tools, and return its whole result as text."""


class McpTool(Tool):
    """One tool of one server, named `<server>_<tool>`."""

    def __init__(
        self,
        host: McpHost,
        server: str,
        tool: str,
        description: str,
        input_schema: dict[str, Any],
        *,
        name: str | None = None,
        read_only: bool = False,
        always_ask: bool = False,
        unless: Mapping[str, frozenset[str]] | None = None,
        from_others: bool = False,
        draft: bool = False,
        annotations: dict[str, Any] | None = None,
    ) -> None:
        self.host = host
        self.server = server
        self.bare_name = tool
        self.name = name or tool_name(server, tool)
        self.parameters = prepare_schema(input_schema)
        self.read_only = read_only
        self.always_ask = always_ask
        # For a tool in always_ask: the calls that need not ask every time,
        # as {argument: the values it may have} from the entry's `unless`.
        self.unless = dict(unless or {})
        note = self.unless_note() if always_ask else ""
        self.description = f"{description} {note}" if note else description
        # Listed in the entry's from_others: its results hold text someone
        # else wrote, such as an email (#258).
        self.outside_text = from_others
        # Listed in the entry's drafts: it writes a draft and sends nothing,
        # so text someone else wrote does not hold it back (#339).
        self.draft = draft
        # The server's own hints (readOnlyHint, destructiveHint): shown by
        # --doctor to help fill in read_only, but never trusted on their own.
        self.annotations = annotations or {}

    @property
    def identity(self) -> str:
        """The server's name with the tool's: `name` joins the two, and once this
        server is gone another's tool can have the same one."""
        return f"{self.server}/{self.bare_name}"

    def kind(self, args: dict[str, Any]) -> Kind:
        return "read" if self.read_only else "external"

    def coerce(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """As every tool's, once each argument is where the schema has it."""
        args, moved = self._put_inside(args)
        args, note = super().coerce(args)
        return args, "\n".join(filter(None, (moved, note)))

    def _put_inside(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """Move an argument the tool does not take into the one object
        argument that has a field of that name.

        Outlook's create-draft-email takes the whole message in one argument,
        `body`, and the message's text is a `body` too.
        bonsai-2:27b gave the text as `body`, with `subject` and
        `toRecipients` beside it. No schema says what a `toRecipients` there
        is, so the list came as text, the server passed it on as it was, and
        Microsoft refused the message (#251). Its update-calendar-event drops
        such fields when there is a `body` as well.

        A field that `body` already has, or that two arguments could hold,
        stays where it is. So does a null: update-calendar-event leaves out
        one beside `body`, and inside it would refuse the call or clear the
        field. Returns the arguments to use and a note for the model, empty
        when nothing was moved.
        """
        takes = self.parameters.get("properties", {})
        fields = {name: _object_fields(spec) for name, spec in takes.items()}
        fixed, moved = dict(args), dict[str, list[str]]()
        for key, value in args.items():
            holders = [name for name, inside in fields.items() if key in inside]
            if key in takes or len(holders) != 1:
                continue
            holder = holders[0]
            held = fixed.get(holder, {})
            if not isinstance(held, dict) or key in held:
                continue
            if isinstance(value, str):
                value = read_text_value(value, fields[holder][key])
            if value is None:
                continue
            fixed[holder] = {**held, key: value}
            del fixed[key]
            moved.setdefault(holder, []).append(key)
        note = "\n".join(
            f"({self.name} takes {', '.join(keys)} inside {holder}: put there.)"
            for holder, keys in moved.items()
        )
        return (fixed, note) if moved else (args, "")

    def lacks(self, args: dict[str, Any]) -> list[str]:
        """The arguments the tool requires that are not in args."""
        return [k for k in self.parameters.get("required") or [] if k not in args]

    def optional(self) -> set[str]:
        """The arguments the tool takes but does not require."""
        takes = self.parameters.get("properties")
        return set(takes if isinstance(takes, dict) else ()) - set(self.lacks({}))

    def asks_always(self, args: dict[str, Any], cwd: Path | None = None) -> bool:
        return self.always_ask and self.spared(args) is None

    def asks_after_outside_text(self, args: dict[str, Any]) -> bool:
        """Every call that acts, but a draft's. An email told Qwen3.5-4B-NPU
        to forward mail, and it did in 4 of 5 runs, with the email marked as
        someone else's text (#339). Only what the entry says tells a tool
        that writes a draft from one that sends: their names do not."""
        return self.kind(args) != "read" and not self.draft

    def computer(self, args: dict[str, Any], cwd: Path | None = None) -> str | None:
        """None: what a path means is up to the server, which may be elsewhere."""
        return None

    def always_covers(
        self, args: dict[str, Any], cwd: Path | None = None
    ) -> str | None:
        return self.spared(args) if self.always_ask else None

    def unless_note(self) -> str:
        """What the model is told of the entry's `unless`, after the tool's
        description: 'For light devices, give domain ["light"] in every call,
        also one that names the device. Without it, the call needs the user's
        approval.'

        Qwen3.5-4B-NPU turned the kitchen lights off with HassTurnOff by name
        alone, and every such call asked (#254). Told only to give the domain,
        it gave it on its first call and left it out once it called each
        light by name; "also one that names the device" kept more of those.

        That wording is for Home Assistant's filters, domain and device_class.
        Any other argument gets 'Give repo "scratch" when the call is only for
        that.', which never asks the model to send a value the call is not
        for. Empty when the `unless` names an argument the tool does not take,
        since no call is spared then.
        """
        takes = self.parameters.get("properties")
        if not self.unless or not isinstance(takes, dict):
            return ""
        kinds, gives = [], []
        for argument, allowed in sorted(self.unless.items()):
            if argument not in takes:
                return ""
            values = sorted(allowed)
            listed = isinstance(takes[argument], dict) and (
                takes[argument].get("type") == "array"
            )
            shown = (json.dumps([v] if listed else v) for v in values)
            kinds.append(" or ".join(values))
            gives.append(f"{argument} {' or '.join(shown)}")
        it = "it" if len(gives) == 1 else "them"
        without = f"Without {it}, the call needs the user's approval."
        if set(self.unless) <= _DEVICE_FILTERS:
            return (
                f"For {' and '.join(kinds)} devices, give {' and '.join(gives)} "
                f"in every call, also one that names the device. {without}"
            )
        return f"Give {' and '.join(gives)} when the call is only for that. {without}"

    def spared(self, args: dict[str, Any]) -> str | None:
        """What a call names that the entry's `unless` lets through, in
        words ("domain light"), or None for a call that asks every time.

        Home Assistant turns a light off and unlocks a door with one tool
        (#160). With `"unless": {"domain": ["light"]}` a call that says it is
        for lights is asked about like any other tool's, and every other call
        still asks each time. The call has to name each argument itself, with
        nothing but the values listed: one that leaves `domain` out could
        reach anything, and so could one that adds a second domain. An
        argument the tool does not take spares nothing either: the server
        would not read it, and would act on the rest of the call.
        """
        if not self.unless:
            return None
        takes = self.parameters.get("properties")
        parts = []
        for argument, allowed in self.unless.items():
            if not isinstance(takes, dict) or argument not in takes:
                return None
            named = _named(args.get(argument))
            if not named or not named <= allowed:
                return None
            parts.append(f"{argument} {', '.join(sorted(named))}")
        return "; ".join(parts)

    def summary(self, args: dict[str, Any]) -> str:
        text = json.dumps(args, ensure_ascii=False)
        return text if len(text) <= 100 else text[:100] + "…"

    def repair(
        self, args: dict[str, Any], ctx: ToolContext
    ) -> tuple[dict[str, Any], str]:
        """Put a long id where the model gave Hearth's short name for it. The
        user is then asked about what the server gets."""
        return ctx.short_ids.restore(self.server, args), ""

    def check_args(self, args: dict[str, Any], ctx: ToolContext | None = None) -> None:
        super().check_args(args, ctx)
        if ctx and (why := ctx.short_ids.refusal(self.server, args)):
            raise ToolError(why)

    def shown(self, text: str, ctx: ToolContext) -> str:
        """What a call brought back, as the model gets it."""
        # Cut last: a cut id would be named as if it were whole.
        return truncate(ctx.short_ids.shorten(self.server, text), ctx.output_limit)

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        try:
            return self.shown(
                self.host.call_tool(self.server, self.bare_name, args), ctx
            )
        except ToolError as exc:
            said = self.shown(str(exc), ctx)
            check = f"{self.name} may have run: check whether it did"
            # Nothing is lost by reading twice.
            if isinstance(exc, StartedError) and not self.read_only:
                raise CallError(
                    f"{check}. {self.server} said that it was still working, and then "
                    "the call ended with this error: ",
                    may_have_run=True,
                    quoted=said,
                ) from exc
            if not isinstance(exc, CallError):
                raise ToolError(said) from exc
            unsure = exc.may_have_run and not self.read_only
            if unsure:
                said += f". {check}"
            raise CallError(said, unsure) from exc


# The arguments Home Assistant picks devices by: an `unless` naming only these
# is told in terms of devices (#254).
_DEVICE_FILTERS = frozenset({"domain", "device_class"})


def _object_fields(spec: Any) -> dict[str, Any]:
    """The fields of an argument that takes an object, with their schemas.
    Pydantic writes an optional one as anyOf the object and null."""
    if not isinstance(spec, dict):
        return {}
    own = spec.get("properties")
    fields = dict(own) if isinstance(own, dict) else {}
    for key in ("anyOf", "oneOf", "allOf"):
        options = spec.get(key)
        for option in options if isinstance(options, list) else []:
            fields.update(_object_fields(option))
    return fields


def _named(value: Any) -> frozenset[str]:
    """The values a call gives an argument: one string, or a list of them.
    Empty for anything else, an empty list among them."""
    if isinstance(value, str):
        return frozenset({value})
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return frozenset(value)
    return frozenset()


def subject(tool: str) -> frozenset[str]:
    """The words of a tool's name that say what it is about: calendar and
    event for update-calendar-event. A word that may be a plural comes with
    what it may be the plural of, so that branches and branch share one.

    The first word is left out, after a group's name (`todo__get_items`) if
    there is one: it says what the tool does (get, create) or whose it is (the
    Hass of HassTurnOn). An email counts as mail.
    """
    group, _, action = tool.rpartition("__")
    words = [*_WORD.findall(group), *_WORD.findall(action)[1:]]
    about = set()
    for word in (word.lower() for word in words if len(word) > 2):
        word = _SAME_WORD.get(word, word)
        about.add(word)
        about.update(
            word.removesuffix(plural) + singular
            for plural, singular in _PLURALS
            if word.endswith(plural)
        )
    return frozenset(about)


def readers_for(tool: McpTool, readers: list[McpTool]) -> list[McpTool]:
    """Those of a server's tools that only read which show what `tool`, one of
    its tools that act, is about. Empty when that cannot be told.

    Those whose names share a word with the tool's, where that tells them
    apart. Where none does, or all do, those with an optional argument the
    tool takes as well, as GetLiveContext has a device's name or area and
    GetDateTime does not. One that they all have tells nothing.

    If that does not tell either, all of them, when they are about one thing:
    no word ties Gmail's create_draft to search_threads and get_thread, nor
    Home Assistant's HassTurnOn to a server's only one, GetLiveContext.
    """
    about = subject(tool.bare_name)
    named = [r for r in readers if about & subject(r.bare_name)]
    if named and len(named) < len(readers):
        return named
    takes = tool.optional().union(tool.lacks({}))
    common = set.intersection(*(r.optional() for r in readers))
    if alike := [r for r in readers if (r.optional() - common) & takes]:
        return alike
    one_thing = frozenset.intersection(*(subject(r.bare_name) for r in readers))
    return readers if named or one_thing or len(readers) == 1 else []


def tool_name(server: str, tool: str) -> str:
    """`<server>_<tool>`, with what a function name cannot hold made _, and
    cut to the 64 characters OpenAI-style names allow."""
    return _NOT_IN_NAME.sub("_", f"{server}_{tool}")[:NAME_LIMIT]


def unique_names(
    proposed: Iterable[tuple[str, str]], taken: Iterable[str]
) -> tuple[dict[tuple[str, str], str], list[str]]:
    """Names for (server, tool) pairs that clash with no other tool.

    A tool whose name is taken, by one of Hearth's own or by an earlier
    server's (two long names cut to the same 64 characters), is left out with
    a notice rather than renamed, so a name always says which tool it is.
    """
    used = set(taken)
    names: dict[tuple[str, str], str] = {}
    notices: list[str] = []
    for server, tool in proposed:
        name = tool_name(server, tool)
        if name in used:
            notices.append(
                f"MCP server {server}: left out its tool {tool!r}, as the name "
                f"{name} is taken by another tool."
            )
            continue
        used.add(name)
        names[(server, tool)] = name
    return names, notices


def suggest_grouped_tool(
    name: str, tools: dict[str, Tool], servers: Iterable[str]
) -> str | None:
    """Suggest a unique action under a different group of the same MCP server.

    Only for an action of two words or more: HassLightSet says which tool was
    meant, but delete, list or Open doesn't, and gh_issues__delete must not be
    pointed at gh_repo__delete.

    `servers` are all the servers Hearth knows, stopped ones too, which have
    no tools left in `tools`: home_lab_lock__SetLevel is home_lab's, and must
    not be pointed at home's light__SetLevel once home_lab has stopped.
    """
    prefix, sep, action = name.rpartition("__")
    if not sep or len(re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+", action)) < 2:
        return None  # "delete" alone says too little
    candidates = [tool for tool in tools.values() if isinstance(tool, McpTool)]
    known = {*servers, *(t.server for t in candidates)}
    # A server name can itself contain underscores. Prefer the longest matching prefix.
    server = max(
        (tool_name(s, "") for s in known if prefix.startswith(tool_name(s, ""))),
        key=len,
        default="",
    )
    if not server or prefix == server:
        return None
    matches = [
        t.name
        for t in candidates
        if tool_name(t.server, "") == server and t.name.endswith("__" + action)
    ]
    return matches[0] if len(matches) == 1 else None


def bare_match(name: str, tools: dict[str, Tool]) -> Tool | None:
    """The MCP tool a call by its bare name meant: HassTurnOn for
    home_HassTurnOn. None when no server, or more than one, has that tool."""
    found = [
        tool
        for tool in tools.values()
        if isinstance(tool, McpTool) and name in (tool.bare_name, tool.name.lower())
    ]
    return found[0] if len(found) == 1 else None


def servers_meant(
    name: str, servers: Iterable[str], tools: dict[str, Tool]
) -> set[str]:
    """The servers of `servers`, running or not, whose tool a made-up name is
    for. Empty when it names none.

    A name that starts with a server's whole name is that server's, the one
    with the longest name: home_lab_lock__SetLevel is home_lab's, not home's.
    Once home_lab had stopped, only home's tools were left to suggest, and
    home_light__SetLevel was offered for it (#293).

    Otherwise the first word is enough, as a model can leave out the rest of
    google-workspace: google_gmail__search is a wrong name for one of its
    tools, not a web search (#272). It can also be a namespace:
    google.search_gmail, or home_lab.lock__SetLevel.
    """
    servers = list(servers)
    namespace, _, bare = name.lower().replace("-", "_").rpartition(".")
    spelled = [f"{namespace}_{bare}" if namespace else bare]
    own = name.rpartition(".")[2] in tools  # functions.web_search is web_search
    if namespace and not own:
        spelled.append(bare)
    # A model writes google_workspace for google-workspace.
    prefixes = {s: tool_name(s, "").lower().replace("-", "_") for s in servers}
    whole = [
        s for s in servers if any(f"{n}_".startswith(prefixes[s]) for n in spelled)
    ]
    if whole:
        longest = max(len(prefixes[s]) for s in whole)
        return {s for s in whole if len(prefixes[s]) == longest}
    starts = {_first_word(namespace)}
    if not own:
        starts.add(_first_word(bare))
    return {s for s in servers if _first_word(s) in starts}


def tools_meant(
    name: str, servers: Iterable[str], tools: dict[str, Tool]
) -> dict[str, Tool]:
    """The tools a made-up name can mean: those of the servers it names
    (servers_meant), otherwise all of them. None when those have stopped.

    Running a tool of Hearth's own for google_gmail__search would send a mail
    query to the web (#272).
    """
    named = servers_meant(name, servers, tools)
    if not named:
        return tools
    return {
        key: tool
        for key, tool in tools.items()
        if isinstance(tool, McpTool) and tool.server in named
    }


def _first_word(name: str) -> str:
    return re.split(r"[_\W]", name.lower(), maxsplit=1)[0]


# -- schemas --------------------------------------------------------------------

_DEFS = ("$defs", "definitions")
# How deep a $ref is followed into itself: a tree of comments can nest
# forever, and the model needs only a level or two to see the shape.
_REF_DEPTH = 3


def prepare_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """A server's inputSchema as a function's parameters.

    The schema is JSON Schema 2020-12 and can hold $ref into $defs. Not every
    model server's tool parsing follows a $ref, and a small model reads a
    schema written out more surely, so local references are put in place.
    A reference into itself is followed three levels, then left as an object.

    An argument's schema can be true (any value) or false (none). true goes as
    {}, which says the same and is what Python servers send; one that is false
    is left out. So `properties` holds only objects, and `required` is a list
    or is not there, whatever the server sent (#519).
    """
    schema = copy.deepcopy(schema) if isinstance(schema, dict) else {}
    defs: dict[str, Any] = {}
    for key in _DEFS:
        if isinstance(found := schema.pop(key, None), dict):
            for name, value in found.items():
                usable = isinstance(value, dict) or value is False
                defs[f"#/{key}/{name}"] = value if usable else {}
    schema.pop("$schema", None)
    # The whole schema can be a reference too, and to false.
    schema = _drop_titles(_inline(schema, defs, ())) or {}
    if schema.get("type") != "object":
        schema = {"type": "object", **schema}
    takes = schema.get("properties")
    schema["properties"] = {
        name: spec if isinstance(spec, dict) else {}
        for name, spec in (takes.items() if isinstance(takes, dict) else ())
        if spec is not False
    }
    # Go writes a list that was never filled as null.
    if not isinstance(schema.get("required", []), list):
        del schema["required"]
    return schema


_SCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions")


def _drop_titles(node: Any) -> Any:
    """The schema without its titles. Pydantic gives every property one
    ("title": "Path" for path), which costs tokens and tells the model nothing
    its name does not. A property named title is kept."""
    if isinstance(node, list):
        return [_drop_titles(item) for item in node]
    if not isinstance(node, dict):
        return node
    kept: dict[str, Any] = {}
    for key, value in node.items():
        if key == "title" and isinstance(value, str):
            continue
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            kept[key] = {name: _drop_titles(sub) for name, sub in value.items()}
        else:
            kept[key] = _drop_titles(value)
    return kept


def _inline(node: Any, defs: dict[str, Any], seen: tuple[str, ...]) -> Any:
    if isinstance(node, list):
        return [_inline(item, defs, seen) for item in node]
    if not isinstance(node, dict):
        return node
    ref = node.get("$ref")
    if isinstance(ref, str) and ref in defs:
        rest = {k: v for k, v in node.items() if k != "$ref"}
        if seen.count(ref) >= _REF_DEPTH:
            return {"type": "object", **rest}
        target = _inline(copy.deepcopy(defs[ref]), defs, (*seen, ref))
        if target is False or not rest:
            return target
        return {**target, **_inline(rest, defs, seen)}
    return {
        key: _inline(value, defs, seen)
        for key, value in node.items()
        if key not in _DEFS
    }


# -- results --------------------------------------------------------------------


def result_text(content: Iterable[Any], structured: Any, is_error: bool) -> str:
    """What a call returned, as text, whole: McpTool.run cuts it.

    Text is joined; an image or audio is a short note, as a small model can do
    nothing with it; structured content is shown as JSON when there is no
    text. `isError` raises ToolError, so the repeat and failure checks see it.
    """
    parts: list[str] = []
    for block in content:
        kind = _field(block, "type")
        if kind == "text":
            parts.append(str(_field(block, "text") or ""))
        elif kind in ("image", "audio"):
            parts.append(f"[{kind} omitted]")
        elif kind == "resource_link":
            parts.append(f"[resource: {_field(block, 'uri')}]")
        elif kind == "resource":
            resource = _field(block, "resource")
            text = _field(resource, "text")
            parts.append(
                str(text)
                if text is not None
                else f"[resource omitted: {_field(resource, 'uri')}]"
            )
    if not "".join(parts).strip() and structured is not None:
        parts = [json.dumps(structured, ensure_ascii=False, indent=1)]
    text = "\n".join(parts)
    if is_error:
        raise ToolError(text) if text else CallError("the tool reported an error")
    return text or "(no output)"


def _field(block: Any, name: str) -> Any:
    if isinstance(block, dict):
        return block.get(name)
    return getattr(block, name, None)


# -- questions a server asks the user -----------------------------------------------


class FormError(ValueError):
    """A server's question is not one Hearth can show: the reason, in a few words."""


@dataclass(frozen=True)
class Choice:
    value: str  # what the server gets back
    label: str  # what the user reads


@dataclass(frozen=True)
class FormField:
    name: str
    label: str
    # choice (one of `choices`), choices (any number of them), yes_no, text,
    # number or integer.
    kind: str
    required: bool = False
    choices: tuple[Choice, ...] = ()
    description: str = ""
    default: Any = None


@dataclass(frozen=True)
class Form:
    """What a server asks the user in the middle of a call (MCP's form
    elicitation): Google's mail server asks this way before it sends."""

    server: str
    tool: str
    message: str
    fields: tuple[FormField, ...]


# What the user answered, by field name. None: they declined.
FormAnswer = dict[str, Any] | None

_FIELD_KINDS = {"string": "text", "number": "number", "integer": "integer"}


def parse_form(server: str, tool: str, message: str, schema: Any) -> Form:
    """A form from the schema a server sent with its question.

    The protocol allows a flat object of strings, numbers, booleans and
    choices, and nothing nested. Anything else raises FormError, and the
    question is declined rather than half shown.
    """
    if not isinstance(schema, dict) or not isinstance(schema.get("properties"), dict):
        raise FormError("its form has no fields")
    required = schema.get("required")
    required = set(required) if isinstance(required, list) else set()
    fields = tuple(
        _form_field(str(name), spec, str(name) in required)
        for name, spec in schema["properties"].items()
    )
    if not fields:
        raise FormError("its form has no fields")
    return Form(server, tool, str(message), fields)


def _form_field(name: str, spec: Any, required: bool) -> FormField:
    if not isinstance(spec, dict):
        raise FormError(f"the field {name} is not described")
    common: dict[str, Any] = {
        "name": name,
        "label": str(spec.get("title") or name),
        "required": required,
        "description": str(spec.get("description") or ""),
        "default": spec.get("default"),
    }
    kind = spec.get("type")
    if kind == "array":
        items = spec.get("items")
        choices = _choices(items if isinstance(items, dict) else {})
        if not choices:
            raise FormError(f"the field {name} is a list without choices")
        return FormField(kind="choices", choices=choices, **common)
    if choices := _choices(spec):
        return FormField(kind="choice", choices=choices, **common)
    if kind == "boolean":
        return FormField(kind="yes_no", **common)
    if kind in _FIELD_KINDS:
        return FormField(kind=_FIELD_KINDS[kind], **common)
    raise FormError(f"the field {name} is of a kind Hearth does not show")


def _choices(spec: dict[str, Any]) -> tuple[Choice, ...]:
    """The choices of a field, however the server wrote them: `enum`, with
    the labels beside it in `enumNames`, or `oneOf` (`anyOf` in a list) of
    {const, title}."""
    values = spec.get("enum")
    if isinstance(values, list) and values:
        names = spec.get("enumNames")
        if not isinstance(names, list) or len(names) != len(values):
            names = values
        return tuple(
            Choice(str(v), str(n or v)) for v, n in zip(values, names, strict=True)
        )
    for key in ("oneOf", "anyOf"):
        options = spec.get(key)
        if isinstance(options, list) and options:
            if not all(isinstance(o, dict) and "const" in o for o in options):
                return ()
            return tuple(
                Choice(str(o["const"]), str(o.get("title") or o["const"]))
                for o in options
            )
    return ()
