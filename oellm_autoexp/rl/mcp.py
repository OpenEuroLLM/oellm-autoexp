"""Model Context Protocol (MCP) client for the RL environments.

MCP servers are separate processes that speak JSON-RPC 2.0 over stdin/stdout, one JSON object per line. This
module starts such a server -- inside the episode's sandbox when one is given -- performs the ``initialize``
handshake, lists its tools and calls them. Tool schemas are converted to the OpenAI function schema that the
policy already sees, so an MCP tool looks like any other tool to the model.

Why this and not a vendor SDK: the compute nodes have no internet and no extra packages, so this is stdlib only,
and the transport is the whole protocol (``initialize`` -> ``notifications/initialized`` -> ``tools/list`` ->
``tools/call``). A server that dies, hangs or writes garbage produces a tool error for the model, never a crash
of the episode runner.
"""

from __future__ import annotations

import collections
import json
import os
import queue
import re
import subprocess
import threading
import time
from typing import Any, Iterable, Mapping, Sequence

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "oellm-autoexp", "version": "1.0"}
_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


class MCPError(RuntimeError):
    """A transport or protocol failure of one MCP server."""


def tool_name(server: str, tool: str, max_len: int = 64) -> str:
    """The name the model sees: ``mcp__<server>__<tool>``, sanitised to the OpenAI charset."""
    raw = f"mcp__{_NAME_RE.sub('_', server)}__{_NAME_RE.sub('_', tool)}"
    return raw[:max_len]


class MCPTool:
    def __init__(self, server: str, name: str, description: str, input_schema: Mapping | None):
        self.server = server
        self.name = name
        self.description = description or f"MCP tool {name} of server {server}"
        self.input_schema = dict(input_schema or {"type": "object", "properties": {}})

    @property
    def exposed_name(self) -> str:
        return tool_name(self.server, self.name)

    def schema(self) -> dict:
        params = dict(self.input_schema)
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        return {"type": "function",
                "function": {"name": self.exposed_name, "description": self.description,
                             "parameters": params}}


class MCPClient:
    """One MCP server process and its JSON-RPC session."""

    def __init__(self, argv: Sequence[str], *, name: str = "mcp", env: Mapping[str, str] | None = None,
                 cwd: str | os.PathLike | None = None, sandbox: Any = None, workspace: Any = None,
                 timeout_s: float = 30.0, startup_timeout_s: float = 30.0, max_log: int = 50):
        if not argv:
            raise ValueError("MCPClient needs a server argv")
        self.argv = [str(a) for a in argv]
        self.name = name
        self.env = dict(env or {})
        self.cwd = str(cwd) if cwd else None
        self.sandbox = sandbox
        self.workspace = workspace
        self.timeout_s = float(timeout_s)
        self.startup_timeout_s = float(startup_timeout_s)
        self.proc: subprocess.Popen | None = None
        self.server_info: dict = {}
        self.capabilities: dict = {}
        self._next_id = 0
        self._pending: dict[int, queue.Queue] = {}
        self._lock = threading.Lock()
        self._notifications: collections.deque = collections.deque(maxlen=max_log)
        self._stderr: collections.deque = collections.deque(maxlen=max_log)
        self._threads: list[threading.Thread] = []
        self._closed = False

    # ---- lifecycle ---------------------------------------------------------------------
    def _stage_module(self) -> list[str] | None:
        """In a sandbox, a ``-m module`` server is copied into the workspace and run from there.

        Landlock's read allowlist does not cover the trainer's source tree, so a server started with
        ``python -m oellm_autoexp...`` could not read its own file. The workspace is writable, and an MCP
        server must be stdlib-only, so staging the single module file keeps the server working and confined.
        """
        if self.sandbox is None or self.workspace is None:
            return None
        argv = self.argv
        if len(argv) < 3 or argv[1] != "-m":
            return None
        mod = argv[2]
        try:
            import importlib.util

            spec = importlib.util.find_spec(mod)
            src = getattr(spec, "origin", None) if spec else None
        except (ImportError, ValueError, ModuleNotFoundError):
            return None
        if not src or not os.path.isfile(src):
            return None
        stage = os.path.join(str(self.workspace.root), ".mcp")
        os.makedirs(stage, exist_ok=True)
        dst = os.path.join(stage, f"{self.name}.py")
        with open(src, "rb") as fh, open(dst, "wb") as out:
            out.write(fh.read())
        return [argv[0], dst, *argv[3:]]

    def _spawn_argv(self) -> tuple[list[str], dict[str, str]]:
        if self.sandbox is not None and self.workspace is not None:
            token = f"mcp-{self.name}"
            staged = self._stage_module()
            argv, env = self.sandbox.build_argv(staged or self.argv, self.workspace, token)
            return argv, {**env, **self.env}
        env = {**os.environ, **self.env}
        return self.argv, env

    def start(self) -> "MCPClient":
        if self.proc is not None:
            return self
        argv, env = self._spawn_argv()
        try:
            self.proc = subprocess.Popen(
                argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1, env=env, cwd=self.cwd, start_new_session=True,
            )
        except OSError as exc:
            raise MCPError(f"cannot start MCP server {self.name!r}: {exc}") from exc
        for target in (self._read_stdout, self._read_stderr):
            th = threading.Thread(target=target, daemon=True, name=f"{self.name}-{target.__name__}")
            th.start()
            self._threads.append(th)
        self.initialize()
        return self

    def _read_stdout(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                self._notifications.append({"bad_json": line[:300]})
                continue
            if not isinstance(msg, dict):
                continue
            if "id" in msg and ("result" in msg or "error" in msg):
                with self._lock:
                    q = self._pending.pop(int(msg["id"]), None)
                if q is not None:
                    q.put(msg)
                else:
                    self._notifications.append(msg)
            else:
                self._notifications.append(msg)

    def _read_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr.append(line.rstrip()[:300])

    def stderr_tail(self, n: int = 5) -> str:
        return "\n".join(list(self._stderr)[-n:])

    # ---- transport ---------------------------------------------------------------------
    def _send(self, payload: Mapping[str, Any]) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise MCPError(f"MCP server {self.name!r} is not running")
        if self.proc.poll() is not None:
            raise MCPError(f"MCP server {self.name!r} exited with {self.proc.returncode}"
                           + (f": {self.stderr_tail(3)}" if self._stderr else ""))
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError) as exc:
            raise MCPError(f"MCP server {self.name!r} closed its stdin: {exc}") from exc

    def _request(self, method: str, params: Mapping | None = None, timeout_s: float | None = None) -> Any:
        with self._lock:
            self._next_id += 1
            rid = self._next_id
            q: queue.Queue = queue.Queue(maxsize=1)
            self._pending[rid] = q
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": dict(params or {})})
        limit = self.timeout_s if timeout_s is None else timeout_s
        try:
            msg = q.get(timeout=limit)
        except queue.Empty:
            with self._lock:
                self._pending.pop(rid, None)
            raise MCPError(f"MCP {method} on {self.name!r} timed out after {limit:.0f}s") from None
        if "error" in msg:
            err = msg["error"] or {}
            raise MCPError(f"MCP {method} on {self.name!r} failed: {err.get('message') or err}")
        return msg.get("result")

    def _notify(self, method: str, params: Mapping | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": dict(params or {})})

    # ---- protocol ----------------------------------------------------------------------
    def initialize(self) -> dict:
        res = self._request("initialize", {"protocolVersion": PROTOCOL_VERSION,
                                           "capabilities": {"roots": {"listChanged": False}},
                                           "clientInfo": CLIENT_INFO},
                            timeout_s=self.startup_timeout_s)
        res = res if isinstance(res, dict) else {}
        self.server_info = dict(res.get("serverInfo") or {})
        self.capabilities = dict(res.get("capabilities") or {})
        self._notify("notifications/initialized")
        return res

    def ping(self) -> bool:
        try:
            self._request("ping")
            return True
        except MCPError:
            return False

    def list_tools(self) -> list[MCPTool]:
        out: list[MCPTool] = []
        cursor = None
        for _ in range(50):  # pagination guard
            params = {"cursor": cursor} if cursor else {}
            res = self._request("tools/list", params)
            res = res if isinstance(res, dict) else {}
            for t in res.get("tools") or []:
                if not isinstance(t, dict) or not t.get("name"):
                    continue
                out.append(MCPTool(self.name, str(t["name"]), str(t.get("description") or ""),
                                   t.get("inputSchema") or t.get("input_schema")))
            cursor = res.get("nextCursor")
            if not cursor:
                break
        return out

    def call_tool(self, tool: str, arguments: Mapping | None = None, timeout_s: float | None = None) -> dict:
        res = self._request("tools/call", {"name": tool, "arguments": dict(arguments or {})}, timeout_s)
        res = res if isinstance(res, dict) else {}
        blocks = []
        for b in res.get("content") or []:
            if isinstance(b, dict) and b.get("type") == "text":
                blocks.append(str(b.get("text") or ""))
            elif isinstance(b, dict) and b.get("type") == "resource":
                blocks.append(json.dumps(b.get("resource"))[:4000])
            elif isinstance(b, dict):
                blocks.append(json.dumps(b)[:4000])
        text = "\n".join(x for x in blocks if x) or "(no content)"
        return {"text": text, "is_error": bool(res.get("isError")),
                "structured": res.get("structuredContent")}

    def notifications(self, n: int = 20) -> list[dict]:
        return list(self._notifications)[-n:]

    def openai_tools(self) -> list[dict]:
        return [t.schema() for t in self.list_tools()]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    self._send({"jsonrpc": "2.0", "id": 0, "method": "shutdown", "params": {}})
                except MCPError:
                    pass
                proc.stdin.close()
        except (OSError, ValueError):
            pass
        for sig in (None, "terminate"):
            if proc.poll() is not None:
                break
            try:
                if sig is None:
                    os.killpg(os.getpgid(proc.pid), 15)
                else:
                    proc.terminate()
            except (ProcessLookupError, PermissionError, OSError):
                pass
            deadline = time.monotonic() + 2.0
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), 9)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        for th in self._threads:
            th.join(timeout=1.0)
        self.proc = None

    def __enter__(self) -> "MCPClient":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"MCPClient({self.name!r}, pid={getattr(self.proc, 'pid', None)})"


class MCPPool:
    """Every configured MCP server of one episode, started once and shared by its tool calls."""

    def __init__(self, specs: Iterable[Mapping], *, sandbox: Any = None, workspace: Any = None,
                 timeout_s: float = 30.0, startup_timeout_s: float = 30.0):
        self.specs = [dict(s) for s in specs or []]
        self.sandbox = sandbox
        self.workspace = workspace
        self.timeout_s = timeout_s
        self.startup_timeout_s = startup_timeout_s
        self.clients: dict[str, MCPClient] = {}
        self.tools: dict[str, tuple[str, MCPTool]] = {}
        self.errors: dict[str, str] = {}

    def start(self) -> "MCPPool":
        for spec in self.specs:
            name = str(spec.get("name") or "")
            argv = spec.get("command")
            if isinstance(argv, str):
                argv = argv.split()
            if not name or not argv:
                continue
            client = MCPClient(list(argv), name=name, env=spec.get("env") or {},
                               cwd=spec.get("cwd"), sandbox=self.sandbox, workspace=self.workspace,
                               timeout_s=self.timeout_s, startup_timeout_s=self.startup_timeout_s)
            try:
                client.start()
                tools = client.list_tools()
                if not tools:
                    raise MCPError(f"MCP server {name!r} exposes no tools"
                                   + (f" (stderr: {client.stderr_tail(3)})" if client.stderr_tail(3) else ""))
                for tool in tools:
                    self.tools[tool.exposed_name] = (name, tool)
                self.clients[name] = client
            except MCPError as exc:
                self.errors[name] = str(exc)
                client.close()
        return self

    def call(self, exposed: str, arguments: Mapping | None) -> dict:
        entry = self.tools.get(exposed)
        if entry is None:
            raise MCPError(f"unknown MCP tool {exposed!r}")
        name, tool = entry
        client = self.clients[name]
        return client.call_tool(tool.name, arguments)

    def schemas(self) -> list[dict]:
        return [t.schema() for _, t in self.tools.values()]

    def close(self) -> None:
        for client in self.clients.values():
            client.close()
        self.clients.clear()
        self.tools.clear()

    def __enter__(self) -> "MCPPool":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()
