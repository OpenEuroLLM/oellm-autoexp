"""MCP tools for the policy: every tool of every configured server, as ``mcp__<server>__<tool>``.

The servers are started once per episode (``rl/mcp.py``) inside the episode's sandbox, so an MCP tool can only
see the workspace. A server that fails to start is reported in the tool description's place: the episode keeps
running with the remaining tools.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from . import Tool, ToolContext, ToolError


def mcp_tools(specs: Sequence[Mapping], *, sandbox: Any = None, workspace: Any = None,
              timeout_s: float = 30.0) -> list[Tool]:
    """Tools of the configured MCP servers. ``specs`` items: {name, command, env?, cwd?}."""
    from ..mcp import MCPError, MCPPool

    pool = MCPPool(specs, sandbox=sandbox, workspace=workspace, timeout_s=timeout_s).start()
    tools: list[Tool] = []
    for exposed, (server, spec) in pool.tools.items():
        def make(name: str, srv: str):
            def fn(ctx: ToolContext, args: dict) -> str:
                try:
                    res = pool.call(name, args)
                except MCPError as exc:
                    raise ToolError(str(exc)) from exc
                if res.get("is_error"):
                    raise ToolError(res["text"])
                return res["text"]

            return fn

        tools.append(Tool(exposed, spec.description, spec.input_schema, make(exposed, server)))
    for name, err in pool.errors.items():
        tools.append(Tool(f"mcp__{name}__error", f"MCP server {name} failed to start: {err}",
                          {"type": "object", "properties": {}},
                          lambda ctx, args, e=err: (_ for _ in ()).throw(ToolError(e))))
    if not tools and specs:
        raise ValueError("no MCP server could be started: " + "; ".join(f"{k}: {v}" for k, v in pool.errors.items()))
    return tools
