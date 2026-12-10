"""Tools from MCP servers, as Hearth's agent sees them (#159).

Nothing here needs the `mcp` extra: the bridge in `mcp_client` makes these
from what each server lists, and runs their calls.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterable
from typing import Any, Protocol

from .tools import Kind, Tool, ToolContext, ToolError, truncate

# OpenAI-style function names: letters, digits, _ and -, at most 64 of them.
NAME_LIMIT = 64
_NOT_IN_NAME = re.compile(r"[^A-Za-z0-9_-]")


class McpHost(Protocol):
    """What runs a call: the bridge, or a stand-in in the tests."""

    def call_tool(self, server: str, tool: str, args: dict[str, Any]) -> str: ...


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
        annotations: dict[str, Any] | None = None,
    ) -> None:
        self.host = host
        self.server = server
        self.bare_name = tool
        self.name = name or tool_name(server, tool)
        self.description = description
        self.parameters = prepare_schema(input_schema)
        self.read_only = read_only
        self.always_ask = always_ask
        # The server's own hints (readOnlyHint, destructiveHint): shown by
        # --doctor to help fill in read_only, but never trusted on their own.
        self.annotations = annotations or {}

    def kind(self, args: dict[str, Any]) -> Kind:
        return "read" if self.read_only else "external"

    def summary(self, args: dict[str, Any]) -> str:
        text = json.dumps(args, ensure_ascii=False)
        return text if len(text) <= 100 else text[:100] + "…"

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        return self.host.call_tool(self.server, self.bare_name, args)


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


def bare_match(name: str, tools: dict[str, Tool]) -> Tool | None:
    """The MCP tool a call by its bare name meant: HassTurnOn for
    home_HassTurnOn. None when no server, or more than one, has that tool."""
    found = [
        tool
        for tool in tools.values()
        if isinstance(tool, McpTool) and name in (tool.bare_name, tool.name.lower())
    ]
    return found[0] if len(found) == 1 else None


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
    """
    schema = copy.deepcopy(schema) if isinstance(schema, dict) else {}
    defs: dict[str, Any] = {}
    for key in _DEFS:
        if isinstance(found := schema.pop(key, None), dict):
            defs.update({f"#/{key}/{name}": value for name, value in found.items()})
    schema.pop("$schema", None)
    schema = _drop_titles(_inline(schema, defs, ()))
    if schema.get("type") != "object":
        schema = {"type": "object", **schema}
    schema.setdefault("properties", {})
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
        return {**target, **_inline(rest, defs, seen)} if rest else target
    return {
        key: _inline(value, defs, seen)
        for key, value in node.items()
        if key not in _DEFS
    }


# -- results --------------------------------------------------------------------


def result_text(
    content: Iterable[Any], structured: Any, is_error: bool, limit: int
) -> str:
    """What a call returned, as the text the model reads.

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
    text = truncate("\n".join(parts), limit)
    if is_error:
        raise ToolError(text or "the tool reported an error")
    return text or "(no output)"


def _field(block: Any, name: str) -> Any:
    if isinstance(block, dict):
        return block.get(name)
    return getattr(block, name, None)
