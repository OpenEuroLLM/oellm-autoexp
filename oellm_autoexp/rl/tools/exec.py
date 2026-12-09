"""Code execution tools (bash, python) running in the episode sandbox.

Each call is a fresh process (no interpreter state carries over between calls; files in
/workspace do). After every call the workspace size is checked against the quota; going
over ends the episode via ``ctx.fatal``.
"""

from __future__ import annotations

from . import Tool, ToolContext, ToolError


def _check(ctx: ToolContext) -> None:
    if ctx.sandbox is None or ctx.workspace is None:
        raise ToolError("code execution is not available in this environment")


def _quota(ctx: ToolContext, text: str) -> str:
    quota = ctx.sandbox.config.workspace_quota_mb << 20
    used = ctx.workspace.usage_bytes()
    if used > quota:
        ctx.fatal = f"workspace quota exceeded ({used} > {quota} bytes)"
        return text + f"\n[{ctx.fatal}; episode terminated]"
    return text


async def bash(ctx: ToolContext, args: dict) -> str:
    _check(ctx)
    timeout = args.get("timeout")
    if timeout is not None:
        timeout = max(1.0, min(float(timeout), ctx.sandbox.config.timeout_s))
    res = await ctx.sandbox.run_bash(args["command"], ctx.workspace, timeout=timeout)
    return _quota(ctx, res.format())


async def python(ctx: ToolContext, args: dict) -> str:
    _check(ctx)
    res = await ctx.sandbox.run_python(args["code"], ctx.workspace)
    return _quota(ctx, res.format())


EXEC_TOOLS = [
    Tool(
        "bash",
        "Run a bash command in /workspace (no network; time and memory limited). "
        "Returns exit code, stdout and stderr.",
        {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "number", "description": "Seconds (capped)."},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        bash,
    ),
    Tool(
        "python",
        "Run a Python 3 program in /workspace (fresh interpreter per call, no network). "
        "Print what you need to see.",
        {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
            "additionalProperties": False,
        },
        python,
    ),
]
