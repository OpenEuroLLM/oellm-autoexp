"""Remote sandbox service: run the episode workspaces and tool calls on the rollout (vLLM) nodes.

Megatron-RL collects rollouts on the trainer, so without this every model-issued command
would run next to the trainer ranks. The service moves the untrusted part to the vLLM nodes:
it owns the episode workspaces (node-local disk), executes the workspace tools (fs + exec,
``REMOTE_TOOLS``) in the local :class:`~oellm_autoexp.rl.sandbox.Sandbox`, and runs the
verifiers that need the workspace. Stdlib only (``ThreadingHTTPServer`` + one asyncio loop
that owns every sandboxed process), so it runs in the training image's python.

    python -m oellm_autoexp.rl.sandbox_service serve --port 8400 --root $TMPDIR/oellm_sbx \\
        --max-concurrency 32 --cpus last:32 [--sandbox-config '{"allow_connect_ports": [8765]}']
    python -m oellm_autoexp.rl.sandbox_service check @$RL_RUN_DIR/sandbox_endpoints.<job>_<step>

HTTP API (JSON bodies; every route but /health needs ``Authorization: Bearer <token>`` when
the service has a token, ``$OELLM_RL_SANDBOX_TOKEN``):

  GET    /health                      {"ok", "backend", "isolation", "caps", "pid"}
  GET    /stats                       {"workspaces", "active_commands", "max_concurrency", ...}
  POST   /workspaces                  {"files": {path: text}, "archive": path, "sandbox": {limits},
                                       "tools": [names], "mock_api": spec} -> {"id"}   (503 if full)
  POST   /workspaces/<id>/call        {"name", "arguments", "max_output_chars"}
                                      -> {"content", "is_error", "fatal"}
  POST   /workspaces/<id>/verify      {"verifier", "visible", "finish_reason", "think_closed",
                                       "call_log", "mock_state"} -> {"reward", "info"}
  GET    /workspaces/<id>/snapshot    {"files": {path: text | null}}
  POST   /workspaces/<id>/keep        {"ttl_s"} -> {"id", "keep_s"}: pin the workspace for ttl_s
                                       (capped at ``MAX_KEEP_S``) beyond the idle TTL, e.g. a
                                       multi-turn RL episode cut by the collection deadline and
                                       continued in the next collection; 0 unpins
  DELETE /workspaces/<id>             {"deleted": bool}
  POST   /verify                      same body as .../verify, no workspace (code verifiers)

A pinned workspace is removed once both its pin and its idle TTL have expired.

Isolation settings (backend, require, seccomp, paths, ``allow_connect_ports``, ``env``) come
only from the service's own ``--sandbox-config``; a client can change the per-command limits
in ``CLIENT_LIMITS`` (capped by ``LIMIT_CAPS``). Workspaces idle for ``--idle-ttl-s`` are
deleted. One global semaphore (``--max-concurrency``) bounds the commands running at once
across all workspaces, so the vLLM server keeps its CPUs (pin with ``--cpus``).

The client side is :class:`SandboxPool` (endpoint list, routing, retries) handing out
:class:`RemoteWorkspace` sessions (pinned to one server) and :class:`RemoteToolSet` (a
ToolSet that forwards the workspace tools); see ``OellmToolUseAgent``.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import hmac
import json
import logging
import os
import shutil
import sys
import tarfile
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence

from .sandbox import Sandbox, SandboxConfig, Workspace, WorkspaceError
from .tools import TOOL_GROUPS, ToolContext, ToolResult, ToolSet, build_toolset, validate_arguments

logger = logging.getLogger(__name__)

REMOTE_TOOLS = tuple(TOOL_GROUPS["fs"] + TOOL_GROUPS["exec"])
# per-command limits a client may set (the rest of the sandbox config is the service's)
CLIENT_LIMITS = ("timeout_s", "cpu_time_s", "memory_mb", "file_size_mb", "max_output_bytes",
                 "workspace_quota_mb", "max_open_files")
LIMIT_CAPS = {"timeout_s": 900.0, "cpu_time_s": 900, "memory_mb": 32768, "file_size_mb": 4096,
              "max_output_bytes": 1 << 22, "workspace_quota_mb": 16384, "max_open_files": 4096}
# longest pin of a workspace (POST .../keep): a deadline-cut episode waits a few collections at most
MAX_KEEP_S = 6 * 3600.0
TOKEN_ENV = "OELLM_RL_SANDBOX_TOKEN"
ENDPOINTS_ENV = "OELLM_RL_SANDBOX_ENDPOINTS"


class ServiceError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


# =========================================================================== server


@dataclasses.dataclass
class _Entry:
    ws: Workspace
    sandbox: Sandbox
    ctx: ToolContext
    toolset: ToolSet
    lock: asyncio.Lock
    created: float
    last_used: float
    busy: int = 0
    keep_until: float = 0.0  # pinned beyond the idle TTL until then (monotonic clock)


def _parse_cpus(spec: str | None) -> list[int] | None:
    """'last:32' (the last 32 allowed cores), 'first:8', or a list '40-79,82'."""
    if not spec:
        return None
    allowed = sorted(os.sched_getaffinity(0))
    if spec.startswith(("last:", "first:")):
        kind, n = spec.split(":")
        n = max(1, min(int(n), len(allowed)))
        return allowed[-n:] if kind == "last" else allowed[:n]
    cpus: list[int] = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        cpus.extend(range(int(lo), int(hi or lo) + 1))
    return [c for c in cpus if c in allowed] or None


class SandboxService:
    """Workspaces + tool execution. Thread-safe entry points (``handle``) for the HTTP
    threads; all sandbox work runs on one asyncio loop in a background thread."""

    def __init__(self, root: str | os.PathLike, sandbox_config: Mapping | None = None,
                 max_concurrency: int = 32, max_workspaces: int = 512,
                 idle_ttl_s: float = 3600.0, gc_interval_s: float = 60.0,
                 token: str | None = None):
        root = Path(root).resolve()
        if str(root).startswith("/gpfs"):
            logger.warning("workspace root %s is on GPFS; use node-local disk ($TMPDIR, /tmp)",
                           root)
        self.root = root
        marker = root / ".oellm_sandbox_service"
        if root.exists():
            if marker.exists():  # leftovers of a crashed service on this port
                shutil.rmtree(root, ignore_errors=True)
            elif any(root.iterdir()):
                raise ValueError(f"workspace root {root} exists and is not a service root; "
                                 "pass an empty or new directory")
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
        marker.touch()
        base = dict(sandbox_config or {})
        base["workspace_root"] = str(root)
        base["max_concurrency"] = max_concurrency
        self.base_config = base
        self.max_concurrency = max_concurrency
        self.max_workspaces = max_workspaces
        self.idle_ttl_s = idle_ttl_s
        self.gc_interval_s = gc_interval_s
        self.token = token or None
        self.default_sandbox = Sandbox(SandboxConfig.from_dict(base))
        self._sandboxes: dict[str, Sandbox] = {json.dumps({}): self.default_sandbox}
        self._entries: dict[str, _Entry] = {}
        self._stats = {"calls": 0, "tool_errors": 0, "verifies": 0, "workspaces_created": 0,
                       "workspaces_gc": 0, "active_commands": 0, "rejected_full": 0,
                       "workspaces_pinned": 0}
        self.started = time.time()
        self.loop = asyncio.new_event_loop()
        self._sem: asyncio.Semaphore | None = None
        self._thread = threading.Thread(target=self._run_loop, name="sandbox-loop", daemon=True)
        self._thread.start()
        self._submit(self._init_loop()).result()

    # ------------------------------------------------------------------ loop plumbing
    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    async def _init_loop(self) -> None:
        self._sem = asyncio.Semaphore(self.max_concurrency)
        self._gc_task = self.loop.create_task(self._gc_loop())

    def _submit(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def run_sync(self, coro, timeout: float | None = None):
        return self._submit(coro).result(timeout)

    def close(self) -> None:
        async def _cleanup():
            self._gc_task.cancel()
            for wid in list(self._entries):
                self._drop(wid)

        try:
            self.run_sync(_cleanup(), timeout=30)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._thread.join(timeout=5)
            if (self.root / ".oellm_sandbox_service").exists():
                shutil.rmtree(self.root, ignore_errors=True)

    # ------------------------------------------------------------------ helpers
    def _sandbox_for(self, limits: Mapping | None) -> Sandbox:
        lim = {}
        for key, value in (limits or {}).items():
            if key in CLIENT_LIMITS and value is not None:
                lim[key] = min(type(LIMIT_CAPS[key])(value), LIMIT_CAPS[key])
        key = json.dumps(lim, sort_keys=True)
        box = self._sandboxes.get(key)
        if box is None:
            box = self._sandboxes[key] = Sandbox(
                SandboxConfig.from_dict({**self.base_config, **lim}))
        return box

    def _get(self, wid: str) -> _Entry:
        entry = self._entries.get(wid)
        if entry is None:
            raise ServiceError(404, f"unknown workspace {wid} (expired or service restarted)")
        entry.last_used = time.monotonic()
        return entry

    def _drop(self, wid: str) -> bool:
        entry = self._entries.pop(wid, None)
        if entry is None:
            return False
        entry.ws.cleanup()
        return True

    async def _gc_loop(self) -> None:
        while True:
            await asyncio.sleep(self.gc_interval_s)
            self.gc()

    def gc(self) -> int:
        now = time.monotonic()
        stale = [w for w, e in self._entries.items()
                 if e.busy == 0 and now - e.last_used > self.idle_ttl_s
                 and e.keep_until <= now]
        for wid in stale:
            self._drop(wid)
        if stale:
            self._stats["workspaces_gc"] += len(stale)
            logger.info("gc: removed %d idle workspaces", len(stale))
        return len(stale)

    # ------------------------------------------------------------------ operations
    async def create(self, body: Mapping) -> dict:
        if len(self._entries) >= self.max_workspaces:
            self.gc()
            if len(self._entries) >= self.max_workspaces:
                self._stats["rejected_full"] += 1
                raise ServiceError(503, f"workspace limit reached ({self.max_workspaces})")
        names = list(body.get("tools") or REMOTE_TOOLS)
        bad = [n for n in names if n not in REMOTE_TOOLS]
        if bad:
            raise ServiceError(400, f"tools not served remotely: {bad}")
        box = self._sandbox_for(body.get("sandbox"))
        files = body.get("files") or {}
        archive = body.get("archive")

        def make() -> Workspace:
            ws = Workspace.create(self.root, files=files)
            if archive:
                with tarfile.open(os.path.expandvars(archive)) as tar:
                    tar.extractall(ws.root, filter="data")
            return ws

        try:
            ws = await asyncio.to_thread(make)
        except (WorkspaceError, OSError, tarfile.TarError) as exc:
            raise ServiceError(400, f"cannot create workspace: {exc}") from None
        wid = uuid.uuid4().hex
        now = time.monotonic()
        self._entries[wid] = _Entry(ws=ws, sandbox=box,
                                    ctx=ToolContext(workspace=ws, sandbox=box),
                                    toolset=build_toolset(names), lock=asyncio.Lock(),
                                    created=now, last_used=now)
        self._stats["workspaces_created"] += 1
        return {"id": wid}

    async def _limited(self, coro):
        assert self._sem is not None
        async with self._sem:
            self._stats["active_commands"] += 1
            try:
                return await coro
            finally:
                self._stats["active_commands"] -= 1

    async def call(self, wid: str, body: Mapping) -> dict:
        entry = self._get(wid)
        name = body.get("name")
        args = body.get("arguments")
        if not isinstance(name, str):
            raise ServiceError(400, "missing tool name")
        entry.busy += 1
        try:
            async with entry.lock:
                entry.ctx.max_output_chars = int(body.get("max_output_chars") or 8000)
                coro = entry.toolset.call(name, args if args is not None else {}, entry.ctx)
                if name in TOOL_GROUPS["exec"]:
                    result = await self._limited(coro)
                else:
                    result = await coro
        finally:
            entry.busy -= 1
            entry.last_used = time.monotonic()
        self._stats["calls"] += 1
        self._stats["tool_errors"] += int(result.is_error)
        return {"content": result.content, "is_error": result.is_error, "fatal": entry.ctx.fatal}

    async def verify(self, wid: str | None, body: Mapping) -> dict:
        from .rewards import compute_reward

        spec = body.get("verifier")
        if not isinstance(spec, Mapping) or "type" not in spec:
            raise ServiceError(400, "missing verifier spec")
        entry = self._get(wid) if wid else None
        box = entry.sandbox if entry else self._sandbox_for(body.get("sandbox"))
        kwargs = dict(visible=body.get("visible") or "",
                      finish_reason=body.get("finish_reason") or "stop",
                      think_closed=bool(body.get("think_closed", True)),
                      workspace=entry.ws if entry else None, sandbox=box,
                      call_log=body.get("call_log") or [], mock_state=body.get("mock_state"))
        if entry:
            entry.busy += 1
        try:
            if entry:
                async with entry.lock:
                    reward, info = await self._limited(compute_reward(spec, **kwargs))
            else:
                reward, info = await self._limited(compute_reward(spec, **kwargs))
        except (ValueError, KeyError, TypeError) as exc:
            raise ServiceError(400, f"verifier error: {type(exc).__name__}: {exc}") from None
        finally:
            if entry:
                entry.busy -= 1
        self._stats["verifies"] += 1
        return {"reward": float(reward), "info": _jsonable(info)}

    async def snapshot(self, wid: str, max_file_bytes: int) -> dict:
        entry = self._get(wid)
        return {"files": await asyncio.to_thread(entry.ws.snapshot, max_file_bytes)}

    async def keep(self, wid: str, body: Mapping) -> dict:
        entry = self._get(wid)
        try:
            ttl = float(body.get("ttl_s") or 0.0)
        except (TypeError, ValueError):
            raise ServiceError(400, "ttl_s must be a number") from None
        ttl = max(0.0, min(ttl, MAX_KEEP_S))
        entry.keep_until = time.monotonic() + ttl if ttl > 0 else 0.0
        self._stats["workspaces_pinned"] += int(ttl > 0)
        return {"id": wid, "keep_s": ttl}

    async def delete(self, wid: str) -> dict:
        return {"deleted": await asyncio.to_thread(self._drop, wid)}

    def health(self) -> dict:
        box = self.default_sandbox
        return {"ok": True, "backend": box.backend, "isolation": sorted(box.isolation),
                "caps": box.caps.describe(), "pid": os.getpid()}

    def stats(self) -> dict:
        return {**self._stats, "workspaces": len(self._entries),
                "max_workspaces": self.max_workspaces, "max_concurrency": self.max_concurrency,
                "uptime_s": round(time.time() - self.started, 1)}

    # ------------------------------------------------------------------ dispatch
    def handle(self, method: str, path: str, query: Mapping[str, str], body: Mapping
               ) -> tuple[int, dict]:
        parts = [p for p in path.split("/") if p]
        try:
            if method == "GET" and parts == ["health"]:
                return 200, self.health()
            if method == "GET" and parts == ["stats"]:
                return 200, self.stats()
            if method == "POST" and parts == ["workspaces"]:
                return 200, self.run_sync(self.create(body))
            if method == "POST" and parts == ["verify"]:
                return 200, self.run_sync(self.verify(None, body))
            if len(parts) >= 2 and parts[0] == "workspaces":
                wid = parts[1]
                if method == "DELETE" and len(parts) == 2:
                    return 200, self.run_sync(self.delete(wid))
                if method == "POST" and parts[2:] == ["call"]:
                    return 200, self.run_sync(self.call(wid, body))
                if method == "POST" and parts[2:] == ["keep"]:
                    return 200, self.run_sync(self.keep(wid, body))
                if method == "POST" and parts[2:] == ["verify"]:
                    return 200, self.run_sync(self.verify(wid, body))
                if method == "GET" and parts[2:] == ["snapshot"]:
                    n = int(query.get("max_file_bytes", 1 << 20))
                    return 200, self.run_sync(self.snapshot(wid, n))
            return 404, {"error": f"no route {method} {path}"}
        except ServiceError as exc:
            return exc.status, {"error": str(exc)}
        except Exception as exc:  # never kill the server thread
            logger.exception("request %s %s failed", method, path)
            return 500, {"error": f"{type(exc).__name__}: {exc}"}


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=repr))


class _Handler(BaseHTTPRequestHandler):
    server_version = "oellm-sandbox/1"
    service: SandboxService  # set by make_server

    def log_message(self, fmt, *args):  # quiet
        logger.debug("%s " + fmt, self.address_string(), *args)

    def _reply(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _dispatch(self, method: str) -> None:
        url = urllib.parse.urlsplit(self.path)
        query = dict(urllib.parse.parse_qsl(url.query))
        token = self.service.token
        if token and url.path != "/health":
            got = self.headers.get("Authorization", "")
            if not hmac.compare_digest(got.encode(), f"Bearer {token}".encode()):
                self._reply(401, {"error": "unauthorized"})
                return
        body: Any = {}
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except ValueError:
                self._reply(400, {"error": "body is not JSON"})
                return
        if not isinstance(body, dict):
            self._reply(400, {"error": "body must be a JSON object"})
            return
        status, payload = self.service.handle(method, url.path, query, body)
        self._reply(status, payload)

    def do_GET(self):  # noqa: N802
        self._dispatch("GET")

    def do_POST(self):  # noqa: N802
        self._dispatch("POST")

    def do_DELETE(self):  # noqa: N802
        self._dispatch("DELETE")


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024
    allow_reuse_address = True


def make_server(service: SandboxService, host: str = "0.0.0.0", port: int = 8400) -> _Server:
    handler = type("Handler", (_Handler,), {"service": service})
    return _Server((host, port), handler)


def serve_in_thread(service: SandboxService, host: str = "127.0.0.1", port: int = 0
                    ) -> tuple[_Server, str]:
    """Start a server in a daemon thread (tests, single-node runs); returns (server, url)."""
    server = make_server(service, host, port)
    threading.Thread(target=server.serve_forever, name="sandbox-http", daemon=True).start()
    return server, f"http://{host}:{server.server_address[1]}"


# =========================================================================== client


class SandboxServiceUnavailable(RuntimeError):
    """No sandbox server could take the request (fail loudly; see sandbox_fallback_local)."""

    is_infra_error = True  # Megatron-RL: the episode becomes a dropped infra_error rollout


class RemoteLost(RuntimeError):
    """The server holding an episode's workspace stopped answering."""

    is_infra_error = True


@dataclasses.dataclass
class Endpoint:
    url: str
    token: str | None = None
    episodes: int = 0  # open workspaces of this client on it
    down_until: float = 0.0

    @property
    def hostport(self) -> tuple[str, int]:
        u = urllib.parse.urlsplit(self.url)
        return u.hostname or "127.0.0.1", u.port or 80


def parse_endpoints(spec: str | Sequence[str] | None) -> list[Endpoint]:
    """``"http://a:8400,http://b:8400"``, a list, or ``"@file"`` with one ``url [token]`` per
    line (rl_node.sh writes it). Environment variables are expanded."""
    if not spec:
        return []
    items: list[str] = []
    if isinstance(spec, str):
        spec = os.path.expandvars(spec.strip())
        if "$" in spec:
            return []
        if spec.startswith("@"):
            path = spec[1:]
            if not os.path.exists(path):
                raise SandboxServiceUnavailable(f"sandbox endpoints file {path} does not exist")
            items = [ln.strip() for ln in Path(path).read_text().splitlines()]
        else:
            items = [s.strip() for s in spec.split(",")]
    else:
        items = [str(s).strip() for s in spec]
    out = []
    for item in items:
        if not item or item.startswith("#"):
            continue
        fields = item.split()
        url = fields[0] if "://" in fields[0] else f"http://{fields[0]}"
        out.append(Endpoint(url.rstrip("/"), fields[1] if len(fields) > 1 else
                            os.environ.get(TOKEN_ENV)))
    return out


async def _http(ep: Endpoint, method: str, path: str, body: Any = None,
                timeout: float = 60.0) -> tuple[int, dict]:
    """Minimal asyncio HTTP/1.1 client (one request per connection, no proxies)."""
    host, port = ep.hostport
    data = b"" if body is None else json.dumps(body).encode()
    head = [f"{method} {path} HTTP/1.1", f"Host: {host}:{port}", "Connection: close",
            "Content-Type: application/json", f"Content-Length: {len(data)}"]
    if ep.token:
        head.append(f"Authorization: Bearer {ep.token}")
    raw = ("\r\n".join(head) + "\r\n\r\n").encode() + data

    async def go() -> tuple[int, dict]:
        reader, writer = await asyncio.open_connection(host, port)
        try:
            writer.write(raw)
            await writer.drain()
            resp = await reader.read()
        finally:
            writer.close()
        header, _, payload = resp.partition(b"\r\n\r\n")
        status = int(header.split(b" ", 2)[1])
        try:
            obj = json.loads(payload.decode("utf-8")) if payload else {}
        except ValueError:
            obj = {"error": payload[:200].decode("utf-8", "replace")}
        return status, obj

    return await asyncio.wait_for(go(), timeout)


def _connect_error(exc: BaseException) -> bool:
    return isinstance(exc, (ConnectionRefusedError, ConnectionResetError, OSError,
                            asyncio.TimeoutError)) and not isinstance(exc, ServiceError)


class SandboxPool:
    """Client over all sandbox servers of a run. New workspaces go to the endpoint with the
    fewest open episodes of this client (ties broken by a hash of the episode key, so many
    trainer processes spread out); endpoints that refuse connections are skipped for
    ``down_s`` seconds. Requests other than creation are pinned to the workspace's server."""

    def __init__(self, endpoints: str | Sequence[str] | Sequence[Endpoint],
                 connect_retries: int = 3, down_s: float = 30.0, call_slack_s: float = 120.0):
        if isinstance(endpoints, (list, tuple)) and endpoints and isinstance(
                endpoints[0], Endpoint):
            self.endpoints = list(endpoints)
        else:
            self.endpoints = parse_endpoints(endpoints)  # type: ignore[arg-type]
        if not self.endpoints:
            raise SandboxServiceUnavailable(f"no sandbox endpoints in {endpoints!r}")
        self.connect_retries = connect_retries
        self.down_s = down_s
        self.call_slack_s = call_slack_s

    def _order(self, key: str) -> list[Endpoint]:
        now = time.monotonic()
        up = [e for e in self.endpoints if e.down_until <= now] or list(self.endpoints)
        h = lambda e: hashlib.sha1(f"{key}|{e.url}".encode()).hexdigest()  # noqa: E731
        return sorted(up, key=lambda e: (e.episodes, h(e)))

    async def create(self, files: Mapping | None = None, archive: str | None = None,
                     sandbox: Mapping | None = None, tools: Sequence[str] | None = None,
                     key: str | None = None) -> "RemoteWorkspace":
        body = {"files": dict(files or {}), "archive": archive, "tools": list(tools or []),
                "sandbox": {k: v for k, v in (sandbox or {}).items() if k in CLIENT_LIMITS}}
        key = key or uuid.uuid4().hex
        errors = []
        for attempt in range(self.connect_retries):
            for ep in self._order(key):
                try:
                    status, obj = await _http(ep, "POST", "/workspaces", body, timeout=120)
                except Exception as exc:  # noqa: BLE001 - transport errors
                    if not _connect_error(exc):
                        raise
                    ep.down_until = time.monotonic() + self.down_s
                    errors.append(f"{ep.url}: {type(exc).__name__}: {exc}")
                    continue
                if status == 200:
                    ep.episodes += 1
                    limits = body["sandbox"]
                    return RemoteWorkspace(self, ep, obj["id"],
                                           float(limits.get("timeout_s") or 30.0))
                errors.append(f"{ep.url}: HTTP {status}: {obj.get('error')}")
                if status not in (503,):  # full -> next server; anything else is our bug
                    raise SandboxServiceUnavailable(f"workspace creation refused: {errors[-1]}")
            await asyncio.sleep(min(2.0 ** attempt, 10.0))
        raise SandboxServiceUnavailable("no sandbox server accepted the workspace: "
                                        + "; ".join(errors[-len(self.endpoints):]))

    async def verify(self, verifier: Mapping, *, sandbox: Mapping | None = None,
                     **kwargs) -> tuple[float, dict]:
        """Stateless verifier run (no episode workspace), e.g. single-turn code tests."""
        body = {"verifier": dict(verifier), **kwargs,
                "sandbox": {k: v for k, v in (sandbox or {}).items() if k in CLIENT_LIMITS}}
        errors = []
        for attempt in range(self.connect_retries):
            for ep in self._order(uuid.uuid4().hex):
                try:
                    status, obj = await _http(ep, "POST", "/verify", body,
                                              timeout=600 + self.call_slack_s)
                except Exception as exc:  # noqa: BLE001
                    if not _connect_error(exc):
                        raise
                    ep.down_until = time.monotonic() + self.down_s
                    errors.append(f"{ep.url}: {type(exc).__name__}: {exc}")
                    continue
                if status == 200:
                    return obj["reward"], obj["info"]
                raise RuntimeError(f"remote verifier failed: HTTP {status}: {obj.get('error')}")
            await asyncio.sleep(min(2.0 ** attempt, 10.0))
        raise SandboxServiceUnavailable("no sandbox server for verify: " + "; ".join(errors))

    def attach(self, descriptor: Mapping) -> "RemoteWorkspace":
        """The workspace of ``RemoteWorkspace.descriptor()`` (an episode resumed in a later
        collection, possibly after an RL checkpoint restore). Its server must be in this pool;
        whether the workspace still exists shows at the first request (``RemoteLost``)."""
        url = descriptor.get("endpoint")
        for ep in self.endpoints:
            if ep.url == url:
                return RemoteWorkspace(self, ep, str(descriptor["id"]),
                                       float(descriptor.get("timeout_s") or 30.0))
        raise RemoteLost(f"sandbox server {url} of workspace {descriptor.get('id')} is not in "
                         "the endpoint list")

    async def health(self) -> list[tuple[str, int, dict]]:
        out = []
        for ep in self.endpoints:
            try:
                status, obj = await _http(ep, "GET", "/stats", timeout=10)
            except Exception as exc:  # noqa: BLE001
                status, obj = 0, {"error": f"{type(exc).__name__}: {exc}"}
            out.append((ep.url, status, obj))
        return out


class RemoteWorkspace:
    """One episode's workspace on one server."""

    def __init__(self, pool: SandboxPool, endpoint: Endpoint, wid: str, timeout_s: float):
        self.pool, self.endpoint, self.id = pool, endpoint, wid
        self.timeout_s = timeout_s
        self.closed = False

    async def _req(self, method: str, path: str, body: Any = None, timeout: float = 60.0
                   ) -> dict:
        try:
            status, obj = await _http(self.endpoint, method, f"/workspaces/{self.id}{path}",
                                      body, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            if _connect_error(exc):
                self.endpoint.down_until = time.monotonic() + self.pool.down_s
                raise RemoteLost(f"sandbox server {self.endpoint.url} unreachable: "
                                 f"{type(exc).__name__}: {exc}") from exc
            raise
        if status == 404:
            raise RemoteLost(obj.get("error", "workspace gone"))
        if status != 200:
            raise RuntimeError(f"sandbox server {self.endpoint.url}: HTTP {status}: "
                               f"{obj.get('error')}")
        return obj

    async def call(self, name: str, arguments: Mapping, max_output_chars: int = 8000) -> dict:
        timeout = self.timeout_s + self.pool.call_slack_s
        return await self._req("POST", "/call", {"name": name, "arguments": dict(arguments),
                                                 "max_output_chars": max_output_chars},
                               timeout=timeout)

    async def verify(self, verifier: Mapping, **kwargs) -> tuple[float, dict]:
        obj = await self._req("POST", "/verify", {"verifier": dict(verifier), **kwargs},
                              timeout=600 + self.pool.call_slack_s)
        return obj["reward"], obj["info"]

    async def snapshot(self, max_file_bytes: int = 1 << 20) -> dict:
        return (await self._req("GET", f"/snapshot?max_file_bytes={int(max_file_bytes)}"))["files"]

    async def keep(self, ttl_s: float) -> float:
        """Pin the workspace for ``ttl_s`` seconds beyond the idle TTL (0 unpins); returns the
        granted pin. Raises ``RemoteLost`` if the workspace is gone."""
        return float((await self._req("POST", "/keep", {"ttl_s": float(ttl_s)}, timeout=30))["keep_s"])

    def descriptor(self) -> dict:
        """Picklable reference to this workspace (``SandboxPool.attach``)."""
        return {"endpoint": self.endpoint.url, "id": self.id, "timeout_s": self.timeout_s}

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.endpoint.episodes = max(0, self.endpoint.episodes - 1)
        try:
            await self._req("DELETE", "", timeout=30)
        except Exception as exc:  # noqa: BLE001 - the server's GC removes it eventually
            logger.debug("remote workspace %s not deleted: %s", self.id, exc)


class RemoteToolSet(ToolSet):
    """ToolSet whose workspace tools (``REMOTE_TOOLS``) run on the episode's server
    (``ctx.extra["remote"]``, a :class:`RemoteWorkspace`); other tools (web, mock APIs) run
    here. A lost server ends the episode (``ctx.fatal``) with an error the model sees."""

    def __init__(self, toolset: ToolSet):
        super().__init__(list(toolset.tools.values()))

    def remote_names(self) -> list[str]:
        return [n for n in self.tools if n in REMOTE_TOOLS]

    async def call(self, name: str, args: Any, ctx: ToolContext) -> ToolResult:
        remote = ctx.extra.get("remote")
        if name not in REMOTE_TOOLS or name not in self.tools or remote is None:
            return await super().call(name, args, ctx)
        entry = {"name": name, "arguments": args}
        ctx.call_log.append(entry)
        problem = validate_arguments(self.tools[name].parameters, args)
        if problem:
            entry["error"] = problem
            return ToolResult(f"Error: {problem}", True)
        try:
            obj = await remote.call(name, args, ctx.max_output_chars)
            result = ToolResult(obj["content"], bool(obj["is_error"]))
            if obj.get("fatal"):
                ctx.fatal = obj["fatal"]
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - never raise into the episode runner
            msg = f"sandbox unavailable ({type(exc).__name__}: {exc})"
            ctx.fatal = msg
            ctx.extra["infra_error"] = msg
            result = ToolResult(f"Error: {msg}; episode terminated", True)
        entry["error"] = result.content if result.is_error else None
        return result


_POOLS: dict[str, SandboxPool] = {}


def shared_pool(spec: str | Sequence[str]) -> SandboxPool:
    """One pool per endpoint spec and process (episode counts are shared by all agents)."""
    key = spec if isinstance(spec, str) else json.dumps(list(spec))
    pool = _POOLS.get(key)
    if pool is None:
        pool = _POOLS[key] = SandboxPool(spec)
    return pool


# =========================================================================== CLI


def _serve(args) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cpus = _parse_cpus(args.cpus)
    if cpus:
        os.sched_setaffinity(0, cpus)  # inherited by every sandboxed command
    cfg = json.loads(args.sandbox_config) if args.sandbox_config else {}
    if args.sandbox_config_file:
        cfg = {**json.loads(Path(args.sandbox_config_file).read_text()), **cfg}
    root = args.root or os.path.join(os.environ.get("TMPDIR") or "/tmp",
                                     f"oellm_sbx_{os.getuid()}_{args.port}")
    token = os.environ.get(TOKEN_ENV) or None
    # stateless code verifiers create their scratch workspaces via Workspace.create(None)
    os.environ["OELLM_RL_WORKSPACE_ROOT"] = os.path.join(root, "verify")
    service = SandboxService(root, cfg, max_concurrency=args.max_concurrency,
                             max_workspaces=args.max_workspaces, idle_ttl_s=args.idle_ttl_s,
                             token=token)
    server = make_server(service, args.host, args.port)
    h = service.health()
    logger.info("sandbox service on %s:%d root=%s backend=%s isolation=%s cpus=%s auth=%s (%s)",
                args.host, server.server_address[1], root, h["backend"], h["isolation"],
                f"{cpus[0]}-{cpus[-1]}({len(cpus)})" if cpus else "all", bool(token), h["caps"])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()
    return 0


def _check(args) -> int:
    pool = SandboxPool(args.endpoints)
    bad = 0
    for url, status, obj in asyncio.run(pool.health()):
        print(url, status, json.dumps(obj))
        bad += int(status != 200)
    return 1 if bad else 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8400)
    s.add_argument("--root", default=None, help="node-local workspace root "
                   "(default $TMPDIR/oellm_sbx_<uid>_<port>)")
    s.add_argument("--max-concurrency", type=int, default=32)
    s.add_argument("--max-workspaces", type=int, default=512)
    s.add_argument("--idle-ttl-s", type=float, default=3600.0)
    s.add_argument("--cpus", default=None, help="'last:32', 'first:8' or '40-79'")
    s.add_argument("--sandbox-config", default=None, help="JSON SandboxConfig overrides")
    s.add_argument("--sandbox-config-file", default=None)
    c = sub.add_parser("check")
    c.add_argument("endpoints", help="comma list or @file")
    args = ap.parse_args(argv)
    return _serve(args) if args.cmd == "serve" else _check(args)


if __name__ == "__main__":
    sys.exit(main())
