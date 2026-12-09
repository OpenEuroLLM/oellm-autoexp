"""Tool-use end-state checkers: workspace files, hidden-test commands, mock-API call logs."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Sequence

from ..sandbox import Sandbox, Workspace
from ..tools.mock_api import args_match


def _norm_text(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.strip().splitlines())


def check_file(content: str | None, exists: bool, check: Any) -> bool:
    """One file check. ``check`` is a string (exact, whitespace-trimmed) or a dict with any
    of: exact, contains, not_contains, regex, json, lines, exists, sha256."""
    if isinstance(check, str):
        check = {"exact": check}
    if "exists" in check and bool(check["exists"]) != exists:
        return False
    if not exists:
        return "exists" in check and not check["exists"]
    if content is None:  # binary / oversized
        return set(check) <= {"exists", "sha256"} and "sha256" not in check
    if "exact" in check and _norm_text(content) != _norm_text(check["exact"]):
        return False
    if "lines" in check and [ln.rstrip() for ln in content.strip().splitlines()] != [
        ln.rstrip() for ln in check["lines"]
    ]:
        return False
    if any(s not in content for s in check.get("contains", [])):
        return False
    if any(s in content for s in check.get("not_contains", [])):
        return False
    if "regex" in check and not re.search(check["regex"], content, re.MULTILINE):
        return False
    if "json" in check:
        try:
            if json.loads(content) != check["json"]:
                return False
        except ValueError:
            return False
    if "sha256" in check and hashlib.sha256(content.encode()).hexdigest() != check["sha256"]:
        return False
    return True


def fs_state_reward(ws: Workspace, spec: Mapping[str, Any]) -> tuple[float, dict]:
    """``spec = {"files": {path: check}, "absent": [paths], "no_other_files": bool,
    "partial": bool}``. Reward 1/0, or the fraction of satisfied checks if partial."""
    results: dict[str, bool] = {}
    for rel, check in spec.get("files", {}).items():
        try:
            path = ws.resolve(rel)
        except ValueError:
            results[rel] = False
            continue
        exists = path.is_file()
        content = None
        if exists:
            try:
                content = path.read_text(encoding="utf-8") if path.stat().st_size < 4 << 20 else None
            except (OSError, UnicodeDecodeError):
                content = None
        results[rel] = check_file(content, exists, check)
    for rel in spec.get("absent", []):
        try:
            results[f"absent:{rel}"] = not ws.resolve(rel).exists()
        except ValueError:
            results[f"absent:{rel}"] = True
    if spec.get("no_other_files"):
        allowed = set(spec.get("files", {}))
        extra = [p.relative_to(ws.root).as_posix() for p in ws.iter_files()]
        results["no_other_files"] = all(e in allowed for e in extra)
    if not results:
        return 0.0, {}
    if spec.get("partial"):
        return sum(results.values()) / len(results), results
    return float(all(results.values())), results


async def command_reward(ws: Workspace, sandbox: Sandbox, spec: Mapping[str, Any]
                         ) -> tuple[float, dict]:
    """Copy hidden files (tests) into the episode workspace AFTER the episode, then run a
    command in the sandbox; pass iff exit code 0 (``expect_stdout`` optionally).
    ``clean`` lists workspace paths removed first (e.g. a planted tests dir)."""
    import shutil

    for rel in spec.get("clean", []):
        target = ws.resolve(rel)
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists() or target.is_symlink():
            target.unlink()
    if spec.get("files"):
        ws.write_files(spec["files"])
    res = await sandbox.run_bash(spec["command"], ws, timeout=spec.get("timeout_s"))
    ok = res.ok and (spec.get("expect_stdout") is None or spec["expect_stdout"] in res.stdout)
    return float(ok), {"returncode": res.returncode, "timed_out": res.timed_out,
                       "stdout": res.stdout[-1000:], "stderr": res.stderr[-1000:]}


def calls_reward(call_log: Sequence[Mapping], spec: Mapping[str, Any],
                 mock_state: Mapping | None = None) -> tuple[float, dict]:
    """``spec = {"required": [{"name", "arguments": {subset}}], "ordered": bool,
    "forbidden": [names], "final_state": {key: value}, "max_calls": int}``."""
    ok_calls = [c for c in call_log if not c.get("error") and c.get("name")]
    info: dict[str, Any] = {}
    required = spec.get("required", [])
    pos = 0
    found = []
    for req in required:
        hits = [i for i, c in enumerate(ok_calls)
                if c["name"] == req["name"] and args_match(req.get("arguments", {}), c["arguments"])
                and (not spec.get("ordered") or i >= pos)]
        if hits:
            found.append(True)
            pos = hits[0] + 1
        else:
            found.append(False)
    info["required"] = found
    forbidden = set(spec.get("forbidden", []))
    info["forbidden_used"] = sorted({c["name"] for c in ok_calls if c["name"] in forbidden})
    state_ok = all((mock_state or {}).get(k) == v for k, v in spec.get("final_state", {}).items())
    info["final_state"] = state_ok
    within = spec.get("max_calls") is None or len(call_log) <= spec["max_calls"]
    info["within_max_calls"] = within
    ok = all(found) and not info["forbidden_used"] and state_ok and within
    return float(ok), info
