"""Generator 3: traces from the ``pi`` coding-agent harness (@earendil-works/pi-coding-agent, MIT) driven by a
self-hosted teacher (tool_traces.md §5).

pi runs its own agent loop and executes its own tools (read / bash / edit / write), so the WHOLE pi process runs
inside our sandbox (oellm_autoexp.rl.sandbox; on MN5 the rlimit + Landlock + seccomp backend):

* episode dir (the sandbox's only writable tree)::

      <ws>/project/   the task workspace = pi's cwd
      <ws>/agent/     PI_CODING_AGENT_DIR: models.json (one provider "teacher" -> the OpenAI-compatible teacher
                      endpoint), settings.json; never the user's ~/.pi
      <ws>/sessions/  --session-dir: pi's session JSONL (the source of the trace)

* read-only: the node prefix (binary + pi package); network: TCP connect only to the teacher port
  (``allow_connect_ports``); pi flags ``--offline --no-extensions --no-skills --no-prompt-templates --no-mcp
  --no-context-files --no-approve`` (no AGENTS.md from parent dirs, no network besides the teacher).
* one ``pi -p`` invocation per user request; follow-ups use ``--continue`` (same session file, same workspace);
  between requests the segment's verifier runs on ``project/`` (tool_sessions.py tasks) and the user simulator may
  rephrase the next request.

Conversion (``session_to_conversation``): pi's session JSONL -> our format. System turn = pi's system prompt
exactly as pi sends it (content + sections joined by blank lines, pi-ai ``getSystemMessageText``) + our
``<tools>`` block with pi's tool schemas (``toolsAdded``), so the model learns this harness as it is; assistant
messages -> ``<think>`` (thinking blocks) + text + one ``<tool_call>`` per toolCall block with pi's tool name and
arguments 1:1; toolResult -> one ``tool`` turn. Host paths are normalized: the project dir -> ``/home/user/project``,
the episode dir -> ``/home/user``, the pi install dir -> ``/usr/local/lib/node_modules/@earendil-works/pi-coding-agent``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import random
import re
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

from oellm_autoexp.rl.chat import system_with_tools, wrap_tool_response
from oellm_autoexp.rl.rewards import compute_reward
from oellm_autoexp.rl.sandbox import Sandbox, Workspace

from .agentic import render_assistant
from .generate import TeacherConfig
from .schema import stable_hash
from .tool_common import add_usage, finalize, teacher_meta
from .tool_domains import PERSONAS
from .tool_filters import FilterConfig, check_conversation
from .user_sim import UserSimulator

CANON_PROJECT = "/home/user/project"
CANON_HOME = "/home/user"
CANON_PI = "/usr/local/lib/node_modules/@earendil-works/pi-coding-agent"
PI_FLAGS = ["--offline", "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-mcp",
            "--no-context-files", "--no-approve"]

# Inside an apptainer --network none container only loopback is available. This launcher starts a
# TCP listener on the container loopback and tunnels it to the host over a bind-mounted Unix socket.
BRIDGE_LAUNCHER = r"""
import asyncio, subprocess, sys, threading
sock, host, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
cmd = sys.argv[4:]
ready = threading.Event()
loop = asyncio.new_event_loop()
async def pipe(src, dst):
    try:
        while True:
            data = await src.read(65536)
            if not data:
                break
            dst.write(data)
            await dst.drain()
    except Exception:
        pass
    finally:
        try:
            dst.close()
        except Exception:
            pass
async def handle(reader, writer):
    try:
        ur, uw = await asyncio.open_unix_connection(sock)
    except Exception:
        try:
            writer.close()
        except Exception:
            pass
        return
    await asyncio.gather(pipe(reader, uw), pipe(ur, writer))
def serve():
    asyncio.set_event_loop(loop)
    async def main():
        srv = await asyncio.start_server(handle, host, port)
        ready.set()
        await srv.serve_forever()
    try:
        loop.run_until_complete(main())
    except Exception:
        ready.set()
threading.Thread(target=serve, daemon=True).start()
if not ready.wait(10):
    sys.exit(125)
sys.exit(subprocess.run(cmd).returncode)
"""


class _UnixProxyBridge:
    """Host-side Unix socket that forwards connections to a local TCP teacher endpoint."""

    def __init__(self, host: str, port: int, socket_path: str):
        self.host, self.port, self.socket_path = host, port, socket_path
        self.server = None

    async def start(self) -> None:
        try:
            os.unlink(self.socket_path)
        except OSError:
            pass
        self.server = await asyncio.start_unix_server(self._handle, path=self.socket_path)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            tr, tw = await asyncio.open_connection(self.host, self.port)
        except Exception:
            writer.close()
            return

        async def pipe(src, dst):
            try:
                while True:
                    data = await src.read(65536)
                    if not data:
                        break
                    dst.write(data)
                    await dst.drain()
            except Exception:
                pass
            finally:
                try:
                    dst.close()
                except Exception:
                    pass

        await asyncio.gather(pipe(reader, tw), pipe(tr, writer))

    async def close(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None
        try:
            os.unlink(self.socket_path)
        except OSError:
            pass


@dataclasses.dataclass
class PiConfig:
    node: str = "node"                       # node binary (absolute path in production)
    pi_root: str = ""                        # the pi package dir (…/node_modules/@earendil-works/pi-coding-agent)
    node_prefix: str | None = None           # read-only path for the sandbox (node install prefix); default: 2 up
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "teacher"
    provider: str = "teacher"
    context_window: int = 65536
    max_tokens: int = 16384
    reasoning: bool = True
    thinking: str = "high"                   # pi --thinking level
    compat: dict = dataclasses.field(default_factory=lambda: {
        "supportsDeveloperRole": False, "supportsStore": False, "maxTokensField": "max_tokens"})
    sampling_params: dict = dataclasses.field(default_factory=dict)  # merged into every request body
    tools: str = "read,bash,edit,write"
    extensions: list[str] = dataclasses.field(default_factory=list)  # local pi packages/files loaded with -e
    system_mode: str = "pi"                  # pi: keep pi's system prompt | ours: replace it (--system-prompt)
    our_system: str = ("You are a coding assistant. Help the user inspect files, run commands and modify code in "
                       "the current working directory.")
    invoke_timeout_s: float = 1800.0
    cpu_time_s: int = 1800
    memory_mb: int = 16384
    rephrase: bool = True
    proxy: bool = True                       # pi -> local TeacherProxy -> teacher (retries, replicas); else direct
    retries: int = 12                        # pi agent-level retries (5 s doubling, capped at 60 s: ~9 min)
    sandbox: dict = dataclasses.field(default_factory=dict)  # extra SandboxConfig keys (backend, require, ...)
    filters: FilterConfig = dataclasses.field(default_factory=lambda: FilterConfig(
        min_assistant_turns=2, max_assistant_turns=60, min_user_turns=1, max_user_turns=6, max_same_call=4,
        max_tool_errors=10))

    @classmethod
    def from_dict(cls, d: Mapping | None) -> "PiConfig":
        d = dict(d or {})
        d.pop("per_teacher", None)  # resolved by the CLI (tool_traces.py run) per teacher
        for key in ("node", "pi_root", "node_prefix"):
            if isinstance(d.get(key), str):
                d[key] = os.path.expandvars(d[key])
        if d.get("extensions"):
            d["extensions"] = [os.path.expandvars(str(x)) for x in d["extensions"]]
        base = cls()
        f = dataclasses.replace(base.filters, **(d.pop("filters", None) or {}))
        return cls(filters=f, **d)

    @property
    def cli(self) -> str:
        return str(Path(self.pi_root) / "dist" / "bundle" / "cli.js")

    def port(self) -> int:
        m = re.match(r"https?://[^/:]+:(\d+)", self.base_url)
        return int(m.group(1)) if m else (443 if self.base_url.startswith("https") else 80)


def pi_version(pi_root: str) -> str:
    try:
        return json.loads((Path(pi_root) / "package.json").read_text())["version"]
    except (OSError, ValueError, KeyError):
        return "?"


def write_agent_dir(agent: Path, cfg: PiConfig) -> None:
    agent.mkdir(parents=True, exist_ok=True)
    model = {"id": cfg.model, "name": cfg.model, "reasoning": cfg.reasoning, "input": ["text"],
             "contextWindow": cfg.context_window, "maxTokens": cfg.max_tokens,
             "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}
    if cfg.sampling_params:
        model["samplingParams"] = dict(cfg.sampling_params)
    models = {"providers": {cfg.provider: {"name": "Teacher", "baseUrl": cfg.base_url, "api": "openai-completions",
                                           "apiKey": "EMPTY", "compat": dict(cfg.compat), "models": [model]}}}
    (agent / "models.json").write_text(json.dumps(models, indent=1))
    # agent-level retries ride over teacher restarts / connection resets (default 3 x 2 s doubling is too short
    # for a vLLM restart); a failed attempt that is retried is skipped in the conversion
    settings = {"defaultProvider": cfg.provider, "defaultModel": cfg.model, "quietStartup": True,
                "telemetry": False, "retry": {"enabled": True, "maxRetries": cfg.retries, "baseDelayMs": 5000,
                                              "maxAgentDelayMs": 60000},
                # a long thinking turn (or a teacher restart behind the proxy) must not hit pi's 5 min idle timeout
                "httpIdleTimeoutMs": int(cfg.invoke_timeout_s * 1000)}
    (agent / "settings.json").write_text(json.dumps(settings, indent=1))


def node_prefix_of(cfg: PiConfig) -> str:
    return cfg.node_prefix or str(Path(cfg.node).parents[1])


def make_sandbox(cfg: PiConfig) -> Sandbox:
    prefix = node_prefix_of(cfg)

    def add_ro(path: str | Path, out: list[str]) -> None:
        for cand in (str(path), str(Path(path).resolve())):
            if cand and cand not in out and os.path.exists(cand):
                out.append(cand)

    ro: list[str] = []
    add_ro(prefix, ro)
    add_ro(cfg.pi_root, ro)
    prefix_real = Path(prefix).resolve()
    for p in cfg.extensions:
        rp = Path(p).resolve()
        if rp.is_relative_to(prefix_real):
            continue  # already covered by the node-prefix bind
        add_ro(Path(p), ro)
        add_ro(Path(p).parent, ro)
    sc = {"timeout_s": cfg.invoke_timeout_s, "cpu_time_s": cfg.cpu_time_s, "memory_mb": cfg.memory_mb,
          "max_output_bytes": 1 << 20, "max_open_files": 4096, "file_size_mb": 256, "workspace_quota_mb": 1024,
          "extra_ro_paths": ro, "allow_connect_ports": [cfg.port()], "require": ["net", "fs", "signal", "syscalls"],
          "max_concurrency": 64, **cfg.sandbox}
    return Sandbox(sc)


def pi_argv(cfg: PiConfig, root_in_sb: str, prompt: str, cont: bool) -> list[str]:
    node_dir = str(Path(cfg.node).resolve().parent)
    env = [f"PI_CODING_AGENT_DIR={root_in_sb}/agent", "PI_OFFLINE=1", "PI_SKIP_VERSION_CHECK=1", "PI_TELEMETRY=0",
           f"HOME={root_in_sb}", "NO_COLOR=1", "TERM=dumb", "USER=user", "LOGNAME=user", "HOSTNAME=sandbox",
           f"PATH={node_dir}:/usr/local/bin:/usr/bin:/bin"]
    ext_args: list[str] = []
    for p in cfg.extensions:
        ext_args += ["-e", p]
    argv = ["/usr/bin/env", "-C", f"{root_in_sb}/project", *env, cfg.node, cfg.cli, "-p", *PI_FLAGS, *ext_args,
            "--session-dir", f"{root_in_sb}/sessions", "--model", f"{cfg.provider}/{cfg.model}",
            "--thinking", cfg.thinking, "--tools", cfg.tools]
    if cfg.system_mode == "ours":
        argv += ["--system-prompt", cfg.our_system]
    if cont:
        argv.append("--continue")
    return argv + ["--", prompt]


# ------------------------------------------------------------------------------------------------ conversion

def read_session(sessions_dir: Path) -> list[dict]:
    files = sorted(sessions_dir.rglob("*.jsonl"))
    if not files:
        return []
    entries = []
    with open(files[-1], encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content or [] if b.get("type") == "text")


def _branch(entries: Sequence[dict]) -> list[dict]:
    """Message entries of the active branch (last entry -> root via parentId)."""
    msgs = [e for e in entries if e.get("type") == "message"]
    by_id = {e["id"]: e for e in entries if "id" in e and e.get("type") != "session"}
    if not msgs:
        return []
    cur, out = msgs[-1], []
    while cur is not None:
        if cur.get("type") == "message":
            out.append(cur)
        cur = by_id.get(cur.get("parentId"))
    return out[::-1]


def normalizer(ws_root: str, pi_root: str, node_prefix: str | None = None):
    pairs = [(str(Path(ws_root) / "project"), CANON_PROJECT), (str(Path(pi_root).resolve()), CANON_PI),
             (str(pi_root), CANON_PI), (str(ws_root), CANON_HOME)]
    if node_prefix:
        pairs.append((str(Path(node_prefix).resolve()), "/usr/local"))
        pairs.append((str(node_prefix), "/usr/local"))
    pairs = sorted(pairs, key=lambda p: -len(p[0]))

    def norm(s: str) -> str:
        for a, b in pairs:
            if a:
                s = s.replace(a, b)
        return s
    return norm


def session_to_conversation(entries: Sequence[dict], norm=lambda s: s) -> tuple[list[dict], list[dict], dict]:
    """pi session entries -> (our-format conversation, tool schemas, info {problems, models, stop_reasons})."""
    conv: list[dict] = []
    sections: dict = {}
    content = ""
    tools: dict[str, dict] = {}
    info: dict = {"problems": [], "models": set(), "stop_reasons": [], "system_updates": 0, "retried_errors": 0,
                  "tool_error_flags": []}
    seen_system = False
    branch = _branch(entries)
    for i, e in enumerate(branch):
        m = e["message"]
        role = m.get("role")
        if role == "system":
            if seen_system and (m.get("sections") or m.get("toolsAdded") or m.get("toolsRemoved") or
                                _text(m.get("content"))):
                info["system_updates"] += 1
                if any(conv_m["role"] != "system" for conv_m in conv):
                    info["problems"].append("pi_mid_conversation_system_update")
            seen_system = True
            content = _text(m.get("content")) or content
            for k, v in (m.get("sections") or {}).items():
                if v is None:
                    sections.pop(k, None)
                else:
                    sections[k] = v
            for t in m.get("toolsAdded") or []:
                tools[t["name"]] = {"type": "function", "function": {
                    "name": t["name"], "description": t.get("description", ""),
                    "parameters": t.get("parameters") or {"type": "object", "properties": {}}}}
            for t in m.get("toolsRemoved") or []:
                tools.pop(t.get("name"), None)
            continue
        if role == "user":
            conv.append({"role": "user", "content": norm(_text(m.get("content")))})
        elif role == "assistant":
            nxt = next((x["message"] for x in branch[i + 1:] if x["message"].get("role") != "system"), None)
            if m.get("stopReason") in ("error", "aborted") and nxt is not None and nxt.get("role") == "assistant":
                info["retried_errors"] += 1     # a failed attempt pi retried: not part of the conversation
                continue
            info["models"].add(m.get("model"))
            info["stop_reasons"].append(m.get("stopReason"))
            if m.get("stopReason") in ("error", "aborted", "length"):
                info["problems"].append(f"pi_stop_{m.get('stopReason')}")
            blocks = m.get("content") or []
            reasoning = "\n\n".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking").strip()
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
            calls = [{"name": b["name"], "arguments": b.get("arguments") or {}} for b in blocks
                     if b.get("type") == "toolCall"]
            calls = json.loads(norm(json.dumps(calls, ensure_ascii=False)))
            conv.append({"role": "assistant", "content": render_assistant(norm(text), norm(reasoning), calls)})
        elif role == "toolResult":
            conv.append({"role": "tool", "content": wrap_tool_response(norm(_text(m.get("content"))))})
            info["tool_error_flags"].append(bool(m.get("isError")))
        else:  # custom / bashExecution / compaction ... entries are not part of this harness's plain runs
            info["problems"].append(f"pi_role_{role}")
    system = "\n\n".join(p for p in [content, *sections.values()] if p)
    schemas = list(tools.values())
    conv.insert(0, {"role": "system", "content": system_with_tools(norm(system), schemas)})
    info["models"] = sorted(x for x in info["models"] if x)
    return conv, schemas, info


# ------------------------------------------------------------------------------------------------ teacher proxy

class TeacherProxy:
    """Local OpenAI-compatible endpoint for pi (the only port its sandbox may reach). Each chat request goes to the
    teacher NON-streaming through ``OpenAIClient`` (replicas, retries with backoff on connection errors / 5xx, so a
    teacher restart or a dropped tunnel never ends a pi session), and the reply is re-emitted as the SSE stream pi asked
    for (role, reasoning, content, tool-call and finish chunks, usage). Also a single place that sees every exact
    request: ``log`` keeps (request, response) pairs when ``keep_log``."""

    def __init__(self, client, keep_log: bool = False, seed: int = 0):
        self.client = client
        self.seed = seed
        self._seen: dict = {}
        self.keep_log = keep_log
        self.log: list = []
        self.server = None
        self.port = None
        self.requests = 0
        self.failures = 0

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> str:
        import asyncio

        self.server = await asyncio.start_server(self._handle, host, port)
        self.port = self.server.sockets[0].getsockname()[1]
        return f"http://{host}:{self.port}/v1"

    async def close(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()

    async def _read(self, reader):
        line = await reader.readline()
        if not line:
            return None, None, None
        method, path, _ = line.decode("latin-1").split(" ", 2)
        headers = {}
        while True:
            h = await reader.readline()
            if h in (b"\r\n", b"\n", b""):
                break
            k, _, v = h.decode("latin-1").partition(":")
            headers[k.strip().lower()] = v.strip()
        body = b""
        if headers.get("transfer-encoding", "").lower() == "chunked":
            while True:
                size = int((await reader.readline()).strip() or b"0", 16)
                if size == 0:
                    await reader.readline()
                    break
                body += await reader.readexactly(size)
                await reader.readline()
        elif headers.get("content-length"):
            body = await reader.readexactly(int(headers["content-length"]))
        return method, path, body

    @staticmethod
    def _resp(writer, code: int, ctype: str, data: bytes) -> None:
        writer.write(f"HTTP/1.1 {code} {'OK' if code == 200 else 'Error'}\r\nContent-Type: {ctype}\r\n"
                     f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode() + data)

    async def _handle(self, reader, writer):
        try:
            method, path, body = await self._read(reader)
            if method is None:
                return
            if method == "GET":
                self._resp(writer, 200, "application/json", json.dumps(
                    {"object": "list", "data": [{"id": self.client.model, "object": "model"}]}).encode())
                return
            req = json.loads(body or b"{}")
            stream = bool(req.pop("stream", False))
            include_usage = bool((req.pop("stream_options", None) or {}).get("include_usage"))
            self.requests += 1
            if "seed" not in req:  # per-request seed: hash(conversation so far, repeat count, run seed)
                key = stable_hash(json.dumps(req.get("messages"), sort_keys=True, ensure_ascii=False))
                self._seen[key] = self._seen.get(key, 0) + 1
                req["seed"] = stable_hash(key, self._seen[key], self.seed) % (1 << 31)
            if stream:  # headers now + SSE comments while the teacher works: pi's idle timer never fires
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                             b"Connection: close\r\n\r\n")
                await writer.drain()
            import asyncio

            # DP session affinity (OpenAIClient.dp_ranks, off unless $OELLM_DP_AFFINITY_RANKS): pi's tool loop
            # re-sends its history every turn, so keep it on one engine's prefix cache
            if getattr(self.client, "dp_ranks", 0):
                from .client import affinity_key

                task = asyncio.ensure_future(self.client.post("/chat/completions", req,
                                                              key=affinity_key(req.get("messages") or [])))
            else:
                task = asyncio.ensure_future(self.client.post("/chat/completions", req))
            while stream and not task.done():
                await asyncio.wait({task}, timeout=15.0)
                if not task.done():
                    writer.write(b": keepalive\n\n")
                    await writer.drain()
            try:
                out, _url, _dt = await task
            except Exception as exc:
                self.failures += 1
                err = {"error": {"message": f"teacher unavailable: {exc!r}"[:500]}}
                if stream:
                    writer.write(b"data: " + json.dumps(err).encode() + b"\n\n")
                else:
                    self._resp(writer, 502, "application/json", json.dumps(err).encode())
                return
            if self.keep_log:
                self.log.append({"request": req, "response": out})
            if not stream:
                self._resp(writer, 200, "application/json", json.dumps(out).encode())
                return
            base = {"id": out.get("id", "chatcmpl-proxy"), "object": "chat.completion.chunk",
                    "created": out.get("created", 0), "model": out.get("model", self.client.model)}

            def send(delta, finish=None, idx=0):
                ch = {"index": idx, "delta": delta, "finish_reason": finish}
                writer.write(b"data: " + json.dumps({**base, "choices": [ch]}).encode() + b"\n\n")
            for c in out.get("choices") or []:
                msg, idx = c.get("message") or {}, c.get("index", 0)
                send({"role": "assistant", "content": ""}, idx=idx)
                for field in ("reasoning_content", "reasoning"):
                    if msg.get(field):
                        send({field: msg[field]}, idx=idx)
                        break
                if msg.get("content"):
                    send({"content": msg["content"]}, idx=idx)
                for k, tc in enumerate(msg.get("tool_calls") or []):
                    send({"tool_calls": [{"index": k, "id": tc.get("id") or f"call_{k}", "type": "function",
                                          "function": tc.get("function") or {}}]}, idx=idx)
                send({}, c.get("finish_reason") or "stop", idx=idx)
            if include_usage:
                writer.write(b"data: " + json.dumps({**base, "choices": [], "usage": out.get("usage") or {}}).encode()
                             + b"\n\n")
            writer.write(b"data: [DONE]\n\n")
        except Exception as exc:  # malformed request: answer instead of hanging pi
            try:
                self._resp(writer, 500, "application/json", json.dumps({"error": {"message": repr(exc)}}).encode())
            except Exception:
                pass
        finally:
            try:
                await writer.drain()
                writer.close()
            except Exception:
                pass


# ------------------------------------------------------------------------------------------------ episode

async def run_pi_session(session: Mapping[str, Any], teacher: TeacherConfig, cfg: PiConfig, sandbox: Sandbox,
                         user: UserSimulator | None = None, workspace_root: str | None = None, seed: int = 0,
                         keep_dir: str | None = None) -> dict:
    rng = random.Random(f"{session['id']}/{seed}/pi")
    rec: dict = {"id": f"{session['id']}:{teacher.name}:pi{seed}", "item_id": session["id"], "generator": "pi",
                 **teacher_meta(teacher), "domain": "tool", "licence": None, "error": None,
                 "meta": {"kind": session["family"], "pi_version": pi_version(cfg.pi_root),
                          "system_mode": cfg.system_mode, "scenario": {"family": session["family"],
                                                                       **(session.get("meta") or {})}}}
    ws = Workspace.create(workspace_root)
    root = ws.root
    proj = root / "project"
    proj.mkdir()
    for rel, text in ((session.get("workspace") or {}).get("files") or {}).items():
        p = proj / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text) if isinstance(text, str) else p.write_bytes(text)
    bridge = None
    eff_cfg = cfg
    if sandbox.backend == "apptainer" and sandbox.config.apptainer_network == "none":
        parsed = urlsplit(cfg.base_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError(f"pi apptainer network bridge needs an http base_url, got {cfg.base_url!r}")
        port = parsed.port or 80
        bridge = _UnixProxyBridge(parsed.hostname, port, str(root / ".teacher_proxy.sock"))
        eff_cfg = dataclasses.replace(cfg, base_url=f"http://127.0.0.1:{port}{parsed.path or '/v1'}")
    write_agent_dir(root / "agent", eff_cfg)
    (root / "sessions").mkdir()
    pws = Workspace(proj, owned=False)
    in_sb = sandbox.workspace_mount or str(root)
    persona = rng.choice(PERSONAS)
    segs: list[dict] = []
    reasons: list[str] = []
    ok = True
    usage: dict = {"assistant": {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0}}
    try:
        if bridge is not None:
            await bridge.start()
            (root / "agent" / "proxy_launcher.py").write_text(BRIDGE_LAUNCHER)
        n_assist = 0
        for i, seg in enumerate(session["segments"]):
            prompt, rephrased = seg["prompt"], False
            if i > 0 and user is not None and eff_cfg.rephrase:
                prompt, rephrased, u = await user.rephrase_u(persona, prompt, seg.get("must_keep") or [],
                                                             seed=stable_hash(rec["id"], "user", i) % (1 << 31))
                add_usage(usage.setdefault("user_sim", {}), u)
            run_cmd = pi_argv(eff_cfg, in_sb, prompt, cont=i > 0)
            if bridge is not None:
                run_cmd = ["python3", f"{in_sb}/agent/proxy_launcher.py", f"{in_sb}/.teacher_proxy.sock",
                           "127.0.0.1", str(eff_cfg.port()), *run_cmd]
            res = await sandbox.run(run_cmd, ws, timeout=cfg.invoke_timeout_s)
            entries = read_session(root / "sessions")
            row = {"rc": res.returncode, "timed_out": res.timed_out, "wall_s": round(res.duration_s, 1),
                   "rephrased": rephrased, "reward": None, "stderr": res.stderr[-400:]}
            segs.append(row)
            if res.returncode != 0 or res.timed_out or not entries:
                reasons.append("pi_failed" if not res.timed_out else "pi_timeout")
                ok = False
                break
            msgs = [e["message"] for e in _branch(entries)]
            assist = [m for m in msgs if m.get("role") == "assistant"]
            new = assist[n_assist:]
            n_assist = len(assist)
            row["turns"] = len(new)
            row["tool_calls"] = sum(1 for m in new for b in m.get("content") or [] if b.get("type") == "toolCall")
            for m in new:
                u = m.get("usage") or {}
                usage["assistant"]["prompt_tokens"] += int(u.get("input") or 0) + int(u.get("cacheRead") or 0)
                usage["assistant"]["completion_tokens"] += int(u.get("output") or 0)
                usage["assistant"]["requests"] += 1
            final = _text(new[-1].get("content")) if new else ""
            if not new or new[-1].get("stopReason") != "stop":
                reasons.append(f"pi_stop_{new[-1].get('stopReason') if new else 'none'}")
                ok = False
                break
            if seg.get("verifier"):
                try:
                    r, info = await compute_reward(seg["verifier"], visible=final, finish_reason="stop",
                                                   think_closed=True, workspace=pws, sandbox=sandbox,
                                                   call_log=[], mock_state=None)
                except Exception as exc:
                    r, info = 0.0, {"verifier_error": repr(exc)[:300]}
                row["reward"], row["info"] = float(r), {k: str(v)[:300] for k, v in (info or {}).items()
                                                         if k != "stderr"}
                if r < 1.0 - 1e-9:
                    reasons.append("verify_failed")
                    ok = False
                    break
            for rel in seg.get("cleanup") or []:
                p = proj / rel
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else (p.unlink() if p.exists() else None)
        entries = read_session(root / "sessions")
        prefix = node_prefix_of(cfg)
        norm = normalizer(str(root) if sandbox.workspace_mount is None else in_sb, cfg.pi_root, prefix)
        conv, schemas, cinfo = session_to_conversation(entries, norm)
        if sandbox.workspace_mount is not None:  # bwrap / apptainer: also map the host path (verifier output)
            host_norm = normalizer(str(root), cfg.pi_root, prefix)
            conv = [{**m, "content": host_norm(m["content"])} for m in conv]
        if keep_dir:
            dst = Path(keep_dir) / re.sub(r"[^\w.-]+", "_", rec["id"])
            shutil.copytree(root / "sessions", dst, dirs_exist_ok=True)
    except Exception as exc:
        if bridge is not None:
            await bridge.close()
        rec.update(error=repr(exc)[:500], keep=False, usage=usage, verify={"ok": False, "segments": segs})
        ws.cleanup()
        return rec
    if bridge is not None:
        await bridge.close()
    ws.cleanup()
    reasons += cinfo["problems"]
    conv, leaks = finalize(conv, {str(root / "project"): CANON_PROJECT, str(root): CANON_HOME})
    if leaks:
        reasons.append("host_leak")
    filt, stats = check_conversation(conv, schemas, cfg.filters, tool_error_flags=cinfo["tool_error_flags"])
    stats["tool_errors"] = sum(cinfo["tool_error_flags"])   # pi's isError (failed commands, bad edits)
    reasons += filt
    stats["recovered"] = bool(ok and stats.get("tool_errors", 0) > 0)
    if leaks:
        stats["host_leaks"] = leaks[:10]
    stats["segments"] = len(segs)
    rec["meta"]["pi_models"] = cinfo["models"]
    rec["meta"]["pi_system_updates"] = cinfo["system_updates"]
    rec.update(conversation=conv, tools=schemas, verify={"ok": ok, "reward": 1.0 if ok else 0.0, "segments": segs},
               stats=stats, usage=usage, keep=not reasons, drop_reasons=sorted(set(reasons), key=reasons.index),
               filter={"ok": not filt, "reasons": filt})
    return rec


def detect_node(explicit: str | None = None) -> tuple[str | None, str | None]:
    """(node binary, pi package root) from explicit / $OELLM_PI_NODE + $OELLM_PI_ROOT / PATH."""
    node = explicit or os.environ.get("OELLM_PI_NODE") or shutil.which("node")
    root = os.environ.get("OELLM_PI_ROOT")
    if not root and node:
        cand = Path(node).resolve().parents[1] / "lib" / "node_modules" / "@earendil-works" / "pi-coding-agent"
        root = str(cand) if cand.exists() else None
    return node, root


__all__ = ["PiConfig", "run_pi_session", "session_to_conversation", "make_sandbox", "detect_node", "write_agent_dir"]
