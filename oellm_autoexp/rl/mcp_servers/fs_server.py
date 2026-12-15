"""A small MCP server over stdio: filesystem tools confined to one root directory.

Used as the reference server of the RL MCP environment (``rl/mcp.py`` starts it, in the sandbox when one is
given). Stdlib only, newline-delimited JSON-RPC 2.0, so it runs anywhere the trainer runs.

    python -m oellm_autoexp.rl.mcp_servers.fs_server --root /workspace

Tools: ``read_file``, ``write_file``, ``list_dir``, ``search_files``. Every path is resolved inside ``--root``;
``..`` and absolute paths cannot leave it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROTOCOL_VERSION = "2025-06-18"
MAX_TEXT = 200_000

TOOLS = [
    {
        "name": "read_file",
        "description": "Read a UTF-8 text file from the workspace.",
        "inputSchema": {"type": "object",
                        "properties": {"path": {"type": "string", "description": "path relative to the root"}},
                        "required": ["path"], "additionalProperties": False},
    },
    {
        "name": "write_file",
        "description": "Write a UTF-8 text file in the workspace (parents are created).",
        "inputSchema": {"type": "object",
                        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                        "required": ["path", "content"], "additionalProperties": False},
    },
    {
        "name": "list_dir",
        "description": "List a directory of the workspace, one entry per line, directories with a trailing /.",
        "inputSchema": {"type": "object",
                        "properties": {"path": {"type": "string", "description": "default: the root"}},
                        "additionalProperties": False},
    },
    {
        "name": "search_files",
        "description": "Search the workspace for a regular expression; returns path:line: text.",
        "inputSchema": {"type": "object",
                        "properties": {"pattern": {"type": "string"}, "path": {"type": "string"},
                                       "max_matches": {"type": "integer"}},
                        "required": ["pattern"], "additionalProperties": False},
    },
]


class Server:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    # ---- helpers -----------------------------------------------------------------------
    def _resolve(self, rel: str | None) -> Path:
        p = (self.root / (rel or ".")).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"path escapes the workspace: {rel}")
        return p

    # ---- tools -------------------------------------------------------------------------
    def read_file(self, path: str) -> str:
        p = self._resolve(path)
        if not p.is_file():
            raise ValueError(f"not a file: {path}")
        return p.read_text(errors="replace")[:MAX_TEXT]

    def write_file(self, path: str, content: str) -> str:
        p = self._resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(content)[:MAX_TEXT])
        return f"wrote {len(str(content))} characters to {path}"

    def list_dir(self, path: str | None = None) -> str:
        p = self._resolve(path)
        if not p.is_dir():
            raise ValueError(f"not a directory: {path}")
        out = []
        for e in sorted(p.iterdir(), key=lambda x: x.name):
            out.append(e.name + ("/" if e.is_dir() else ""))
        return "\n".join(out) or "(empty)"

    def search_files(self, pattern: str, path: str | None = None, max_matches: int = 50) -> str:
        import re

        rx = re.compile(pattern)
        base = self._resolve(path)
        hits: list[str] = []
        files = [base] if base.is_file() else sorted(base.rglob("*"))
        for f in files:
            if not f.is_file() or f.stat().st_size > 2_000_000:
                continue
            try:
                for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{f.relative_to(self.root)}:{i}: {line.strip()[:300]}")
                        if len(hits) >= int(max_matches):
                            return "\n".join(hits)
            except OSError:
                continue
        return "\n".join(hits) or "(no matches)"

    def call(self, name: str, args: dict) -> dict:
        fn = {"read_file": self.read_file, "write_file": self.write_file, "list_dir": self.list_dir,
              "search_files": self.search_files}.get(name)
        if fn is None:
            return {"content": [{"type": "text", "text": f"unknown tool {name!r}"}], "isError": True}
        try:
            text = fn(**args)
            return {"content": [{"type": "text", "text": text}], "isError": False}
        except Exception as exc:  # noqa: BLE001 - an MCP tool error is a normal response
            return {"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True}


def handle(server: Server, msg: dict) -> dict | None:
    method = msg.get("method")
    mid = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": mid,
                "result": {"protocolVersion": PROTOCOL_VERSION,
                           "capabilities": {"tools": {"listChanged": False}},
                           "serverInfo": {"name": "oellm-fs", "version": "1.0"}}}
    if method in ("notifications/initialized", "initialized", "notifications/cancelled"):
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        res = server.call(str(params.get("name") or ""), dict(params.get("arguments") or {}))
        return {"jsonrpc": "2.0", "id": mid, "result": res}
    if mid is None:
        return None
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method!r}"}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.getcwd())
    a = ap.parse_args(argv)
    server = Server(a.root)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None,
                                         "error": {"code": -32700, "message": "parse error"}}) + "\n")
            sys.stdout.flush()
            continue
        out = handle(server, msg) if isinstance(msg, dict) else None
        if out is not None:
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
