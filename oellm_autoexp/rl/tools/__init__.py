"""Tools exposed to the policy: schema + async implementation + per-episode context.

A :class:`ToolSet` maps names to :class:`Tool` objects; :meth:`ToolSet.call` validates the
arguments against the JSON schema (required keys, basic types), runs the tool, converts any
exception into an error string for the model, and truncates long outputs.

Tools never raise into the episode runner; a tool can end the episode by setting
``ctx.fatal`` (e.g. workspace over quota).
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
from typing import Any, Awaitable, Callable, Mapping, Sequence

from ..sandbox import Sandbox, Workspace

_JSON_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


@dataclasses.dataclass
class ToolContext:
    """Per-episode state handed to every tool call."""

    workspace: Workspace | None = None
    sandbox: Sandbox | None = None
    web: Any = None  # WebBackend (search/fetch)
    mock_api: Any = None  # MockAPI state
    max_output_chars: int = 8000
    fatal: str | None = None  # set by a tool to end the episode
    call_log: list[dict] = dataclasses.field(default_factory=list)
    extra: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class ToolResult:
    content: str
    is_error: bool = False


ToolFn = Callable[[ToolContext, dict], Awaitable[str] | str]


@dataclasses.dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: ToolFn

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolError(Exception):
    """Raised by tools for a user-facing error message (no traceback shown)."""


def validate_arguments(schema: Mapping[str, Any], args: Mapping[str, Any]) -> str | None:
    if not isinstance(args, Mapping):
        return "arguments must be a JSON object"
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in args:
            return f"missing required argument '{key}'"
    if schema.get("additionalProperties") is False:
        extra = sorted(set(args) - set(props))
        if extra:
            return f"unknown argument(s): {', '.join(extra)}"
    for key, value in args.items():
        spec = props.get(key)
        if not spec or "type" not in spec:
            continue
        types = spec["type"] if isinstance(spec["type"], list) else [spec["type"]]
        if value is None and "null" in types:
            continue
        py: list[type] = []
        for name in types:
            t = _JSON_TYPES.get(name)
            if t is not None:
                py.extend(t if isinstance(t, tuple) else (t,))
        if isinstance(value, bool) and "boolean" not in types:
            return f"argument '{key}' must be of type {'/'.join(types)}"
        if py and not isinstance(value, tuple(py)):
            return f"argument '{key}' must be of type {'/'.join(types)}"
        if "enum" in spec and value not in spec["enum"]:
            return f"argument '{key}' must be one of {spec['enum']}"
    return None


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    keep = max(0, limit - 80)
    return text[:keep] + f"\n... [truncated {len(text) - keep} of {len(text)} characters]"


class ToolSet:
    def __init__(self, tools: Sequence[Tool]):
        self.tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self.tools:
                raise ValueError(f"duplicate tool {tool.name}")
            self.tools[tool.name] = tool

    def __contains__(self, name: str) -> bool:
        return name in self.tools

    def __len__(self) -> int:
        return len(self.tools)

    def names(self) -> list[str]:
        return list(self.tools)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    async def call(self, name: str, args: Any, ctx: ToolContext) -> ToolResult:
        entry = {"name": name, "arguments": args}
        ctx.call_log.append(entry)
        tool = self.tools.get(name)
        if tool is None:
            entry["error"] = "unknown tool"
            return ToolResult(
                f"Error: unknown tool '{name}'. Available tools: {', '.join(self.tools)}", True
            )
        problem = validate_arguments(tool.parameters, args)
        if problem:
            entry["error"] = problem
            return ToolResult(f"Error: {problem}", True)
        try:
            out = tool.fn(ctx, dict(args))
            if inspect.isawaitable(out):
                out = await out
            result = ToolResult(truncate(str(out), ctx.max_output_chars))
        except asyncio.CancelledError:
            raise
        except ToolError as exc:
            result = ToolResult(f"Error: {exc}", True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            msg = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
            result = ToolResult(f"Error: {type(exc).__name__}: {msg}", True)
        entry["error"] = result.content if result.is_error else None
        return result


def build_toolset(names: Sequence[str], mock_api_spec: Mapping | None = None) -> ToolSet:
    """Build a ToolSet from tool names (see ``TOOL_FACTORIES``) plus task mock APIs."""
    from .exec import EXEC_TOOLS
    from .fs import FS_TOOLS
    from .mock_api import mock_tools
    from .web import WEB_TOOLS

    registry = {t.name: t for t in (*FS_TOOLS, *EXEC_TOOLS, *WEB_TOOLS)}
    tools = []
    for name in names:
        if name not in registry:
            raise ValueError(f"unknown tool {name!r}; known: {sorted(registry)}")
        tools.append(registry[name])
    if mock_api_spec:
        tools.extend(mock_tools(mock_api_spec))
    return ToolSet(tools)


TOOL_GROUPS = {
    "fs": ["list_dir", "read_file", "write_file", "edit_file", "grep", "glob"],
    "exec": ["bash", "python"],
    "web": ["web_search", "web_fetch"],
}


def expand_tool_names(names: Sequence[str]) -> list[str]:
    out: list[str] = []
    for name in names:
        for n in TOOL_GROUPS.get(name, [name]):
            if n not in out:
                out.append(n)
    return out
