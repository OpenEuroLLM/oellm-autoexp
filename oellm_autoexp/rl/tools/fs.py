"""File-system tools confined to the episode workspace (shown to the model as /workspace).

These run in-process (they are our code, not model code); every path goes through
:meth:`Workspace.resolve`, which rejects ``..``, foreign absolute paths and symlinks that
resolve outside the workspace.
"""

from __future__ import annotations

import fnmatch
import os
import re

from . import Tool, ToolContext, ToolError

MAX_READ_BYTES = 2 << 20
MAX_LIST_ENTRIES = 500
MAX_GREP_MATCHES = 200


def _ws(ctx: ToolContext):
    if ctx.workspace is None:
        raise ToolError("no workspace in this environment")
    return ctx.workspace


def _visible(name: str) -> bool:
    return name not in (".tmp", ".sandbox")


def list_dir(ctx: ToolContext, args: dict) -> str:
    ws = _ws(ctx)
    root = ws.resolve(args.get("path", "."), must_exist=True)
    if not root.is_dir():
        raise ToolError(f"not a directory: {ws.display(root)}")
    depth = max(1, min(int(args.get("depth", 1)), 5))
    lines: list[str] = []
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if _visible(d))
        rel_depth = len(os.path.normpath(dirpath).split(os.sep)) - base_depth
        if rel_depth >= depth:
            dirnames[:] = []
        for d in dirnames:
            lines.append(os.path.relpath(os.path.join(dirpath, d), root) + "/")
        for f in sorted(filenames):
            p = os.path.join(dirpath, f)
            try:
                size = os.lstat(p).st_size
            except OSError:
                size = 0
            lines.append(f"{os.path.relpath(p, root)}  ({size} bytes)")
        if len(lines) > MAX_LIST_ENTRIES:
            break
    lines.sort()
    if not lines:
        return f"{ws.display(root)} is empty"
    more = len(lines) - MAX_LIST_ENTRIES
    lines = lines[:MAX_LIST_ENTRIES] + ([f"... {more} more entries"] if more > 0 else [])
    return f"{ws.display(root)}:\n" + "\n".join(lines)


def read_file(ctx: ToolContext, args: dict) -> str:
    ws = _ws(ctx)
    path = ws.resolve(args["path"], must_exist=True)
    if path.is_dir():
        raise ToolError(f"is a directory: {ws.display(path)} (use list_dir)")
    if path.stat().st_size > MAX_READ_BYTES:
        raise ToolError(f"file too large to read ({path.stat().st_size} bytes); use grep")
    data = path.read_bytes()
    if b"\0" in data[:8192]:
        return f"[binary file, {len(data)} bytes]"
    lines = data.decode("utf-8", "replace").splitlines()
    offset = max(1, int(args.get("offset", 1)))
    limit = args.get("limit")
    end = len(lines) if limit is None else min(len(lines), offset - 1 + max(0, int(limit)))
    if not lines:
        return "[empty file]"
    if offset > len(lines):
        raise ToolError(f"offset {offset} beyond end of file ({len(lines)} lines)")
    body = "\n".join(f"{i:6d}\t{lines[i - 1]}" for i in range(offset, end + 1))
    if end < len(lines):
        body += f"\n... [{len(lines) - end} more lines]"
    return body


def write_file(ctx: ToolContext, args: dict) -> str:
    ws = _ws(ctx)
    path = ws.resolve(args["path"])
    if path.is_dir():
        raise ToolError(f"is a directory: {ws.display(path)}")
    content = args["content"]
    if len(content.encode()) > MAX_READ_BYTES:
        raise ToolError("content too large")
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    path.write_text(content, encoding="utf-8")
    verb = "Overwrote" if existed else "Created"
    return f"{verb} {ws.display(path)} ({len(content.encode())} bytes)"


def edit_file(ctx: ToolContext, args: dict) -> str:
    ws = _ws(ctx)
    path = ws.resolve(args["path"], must_exist=True)
    old, new = args["old_str"], args["new_str"]
    if old == "":
        raise ToolError("old_str must not be empty (use write_file to create files)")
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count == 0:
        raise ToolError(f"old_str not found in {ws.display(path)}")
    if count > 1 and not args.get("replace_all", False):
        raise ToolError(
            f"old_str occurs {count} times in {ws.display(path)}; add context to make it "
            "unique or set replace_all"
        )
    text = text.replace(old, new) if args.get("replace_all") else text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")
    return f"Edited {ws.display(path)} ({count if args.get('replace_all') else 1} replacement(s))"


def grep(ctx: ToolContext, args: dict) -> str:
    ws = _ws(ctx)
    root = ws.resolve(args.get("path", "."), must_exist=True)
    flags = re.IGNORECASE if args.get("ignore_case") else 0
    try:
        pattern = re.compile(args["pattern"], flags)
    except re.error as exc:
        raise ToolError(f"invalid regex: {exc}") from None
    include = args.get("include")
    if root.is_file():
        files = [root]
    else:
        files = (p for p in ws.iter_files() if root == ws.root or root in p.parents)
    matches: list[str] = []
    for path in files:
        if include and not fnmatch.fnmatch(path.name, include):
            continue
        try:
            if path.is_symlink() or path.stat().st_size > MAX_READ_BYTES:
                continue
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                matches.append(f"{ws.display(path)}:{lineno}: {line[:300]}")
                if len(matches) >= MAX_GREP_MATCHES:
                    return "\n".join(matches) + "\n... [match limit reached]"
    return "\n".join(matches) if matches else "No matches."


def glob_files(ctx: ToolContext, args: dict) -> str:
    ws = _ws(ctx)
    pattern = args["pattern"]
    if pattern.startswith("/workspace/"):
        pattern = pattern[len("/workspace/"):]
    if os.path.isabs(pattern) or ".." in pattern.split("/"):
        raise ToolError("pattern must be relative to /workspace")
    out = []
    for path in sorted(ws.root.glob(pattern)):
        try:
            ws.resolve(path)
        except ValueError:
            continue
        rel = path.relative_to(ws.root)
        if any(not _visible(p) for p in rel.parts):
            continue
        out.append(ws.display(path) + ("/" if path.is_dir() else ""))
        if len(out) >= MAX_LIST_ENTRIES:
            out.append("... [limit reached]")
            break
    return "\n".join(out) if out else "No files matched."


def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required,
            "additionalProperties": False}


_PATH = {"type": "string", "description": "Path relative to /workspace (or absolute under it)."}

FS_TOOLS = [
    Tool(
        "list_dir",
        "List files and directories under a path in the workspace.",
        _schema({"path": _PATH, "depth": {"type": "integer", "description": "Recursion depth (1-5, default 1)."}}, []),
        list_dir,
    ),
    Tool(
        "read_file",
        "Read a text file with line numbers. Optionally a line range.",
        _schema({"path": _PATH,
                 "offset": {"type": "integer", "description": "First line (1-based)."},
                 "limit": {"type": "integer", "description": "Number of lines."}}, ["path"]),
        read_file,
    ),
    Tool(
        "write_file",
        "Create or overwrite a text file with the given content.",
        _schema({"path": _PATH, "content": {"type": "string"}}, ["path", "content"]),
        write_file,
    ),
    Tool(
        "edit_file",
        "Replace an exact string in a file (must be unique unless replace_all is true).",
        _schema({"path": _PATH, "old_str": {"type": "string"}, "new_str": {"type": "string"},
                 "replace_all": {"type": "boolean"}}, ["path", "old_str", "new_str"]),
        edit_file,
    ),
    Tool(
        "grep",
        "Search file contents with a Python regular expression.",
        _schema({"pattern": {"type": "string"}, "path": _PATH,
                 "include": {"type": "string", "description": "Filename glob, e.g. *.py"},
                 "ignore_case": {"type": "boolean"}}, ["pattern"]),
        grep,
    ),
    Tool(
        "glob",
        "Find files by glob pattern relative to /workspace, e.g. **/*.py.",
        _schema({"pattern": {"type": "string"}}, ["pattern"]),
        glob_files,
    ),
]
