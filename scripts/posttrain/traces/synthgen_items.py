#!/usr/bin/env python3
"""Item files of the synthgen tranche-1 plan that items_v0 does not hold
(config/posttrain/traces/synthgen_tranche1.yaml, docs/nucleus_hybrid_posttraining/synthgen_mn5.md §2).

Typed launch: config/experiments/korbi/posttrain/synthgen_items_mn5.yaml (``tool``, MN5 login, ``job.local``: a detached login process, no Slurm)
and synthgen_items_longctx_local.yaml (``longctx``, the workstation: MN5 has no internet). Both are resumable and
idempotent: a file whose line count matches its target is never rebuilt, only recorded in ``_manifest.json``.

    synthgen_items.py tool    --out DIR                         # fc_items, sessions_env, sessions_pi
    synthgen_items.py longctx --out DIR --remote marenostrum_new  # FinePDFs-Edu docs, streamed to MN5
    synthgen_items.py status  --out DIR [--remote HOST]

``tool``: every file is built by ``tool_traces.py`` subprocesses, one per chunk (``<out>/_parts/<name>/cNNN.jsonl``,
written to a tmp name and renamed when complete), then concatenated and renamed into place. The MN5 login kills a
process after 300 s of CPU time; one ``sessions --n 12000`` takes ~220 s CPU on the workstation and did not finish on
the login, so ``sessions_pi`` is built in 12 chunks of 1,000 sessions (~20 s each, chunk c uses seed
``1000 * seed + c``; the session ids carry the chunk seed, so they stay unique). A killed run continues with the
missing chunks.

``longctx``: ``--n`` FinePDFs-Edu documents (8k-56k tokens, not truncated, mean edu score >= 2) of a pinned revision,
appended to ``<name>.jsonl.part`` (on ``--remote`` through ssh, nothing is stored on the workstation); a rerun skips
the ids already in the part file (a torn last line is cut first), the part is renamed when complete. A complete file
that is shorter than its target (an older partial fetch) is moved to ``_old/`` and rebuilt.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = "/gpfs/projects/ehpc533/users/korbip/data/posttrain/synth/_items"
MANIFEST = "_manifest.json"

# name -> tool_traces.py subcommand, target count, seed, chunks
TOOL_ITEMS = {
    "fc_items": {"cmd": ["fc-pool", "--sim", "0"], "n": 20000, "seed": 0, "chunks": 1,
                 "what": "mock-domain function-calling scenarios (no teacher-designed ones)"},
    "sessions_env": {"cmd": ["sessions"], "n": 12000, "seed": 0, "chunks": 1,
                     "what": "env-gen tool sessions (data / repo / fs families)"},
    "sessions_pi": {"cmd": ["sessions"], "n": 12000, "seed": 1, "chunks": 12,
                    "what": "pi-harness tool sessions (same families, other seeds)"},
}

LONGCTX = {
    "name": "longctx_docs", "n": 3000, "repo": "HuggingFaceFW/finepdfs-edu",
    "revision": "9cfabe2127faca99b3d5c4dc6d1fcb397399ebde", "lang": "eng_Latn", "files": 100, "rounds": 20,
    "min_tokens": 8000, "max_tokens": 56000, "min_edu": 2.0, "seed": 0,
    "licence": "ODC-By 1.0, subject to CommonCrawl terms of use (registry_v0.yaml: finepdfs_edu_longctx)",
}


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S} cpu={time.process_time():.0f}s] {msg}", flush=True)


def chunk_sizes(n: int, chunks: int) -> list[int]:
    return [n // chunks + (1 if c < n % chunks else 0) for c in range(chunks)]


def chunk_seed(seed: int, chunks: int, c: int) -> int:
    return seed if chunks == 1 else 1000 * seed + c


# --------------------------------------------------------------------------- stores (local dir / ssh)


class LocalStore:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.where = str(self.root)

    def path(self, name: str) -> str:
        return str(self.root / name)

    def mkdir(self, name: str = "") -> None:
        (self.root / name).mkdir(parents=True, exist_ok=True)

    def exists(self, name: str) -> bool:
        return (self.root / name).exists()

    def read_text(self, name: str) -> str | None:
        p = self.root / name
        return p.read_text() if p.exists() else None

    def write_text(self, name: str, text: str) -> None:
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f".tmp{os.getpid()}")
        tmp.write_text(text)
        os.replace(tmp, p)

    def rename(self, src: str, dst: str) -> None:
        (self.root / dst).parent.mkdir(parents=True, exist_ok=True)
        os.replace(self.root / src, self.root / dst)

    def info(self, name: str, want_ids: bool = False) -> dict:
        """lines / bytes / sha256 (and ids) of a jsonl file; a torn last line (no newline) is cut first."""
        return _file_info(self.root / name, want_ids)

    def open_append(self, name: str):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        return open(p, "a", encoding="utf-8")


def _file_info(path: Path, want_ids: bool = False) -> dict:
    if not path.exists():
        return {"exists": False}
    size = path.stat().st_size
    if size:
        with open(path, "rb") as fh:
            fh.seek(-1, 2)
            torn = fh.read(1) != b"\n"
        if torn:  # an interrupted append: drop the partial record
            with open(path, "rb+") as fh:
                data = fh.read()
                fh.truncate(data.rfind(b"\n") + 1)
    h, lines, ids = hashlib.sha256(), 0, []
    with open(path, "rb") as fh:
        for line in fh:
            h.update(line)
            lines += 1
            if want_ids:
                ids.append(json.loads(line)["id"])
    out = {"exists": True, "lines": lines, "bytes": path.stat().st_size, "sha256": h.hexdigest()}
    if want_ids:
        out["ids"] = ids
    return out


_REMOTE_INFO = r"""
import hashlib, json, os, sys
from pathlib import Path
""" + "\n".join(__import__("inspect").getsource(_file_info).splitlines()) + r"""
print(json.dumps(_file_info(Path(sys.argv[1]), sys.argv[2] == "1")))
"""


class SshStore(LocalStore):
    """The same operations on ``host:root`` through ssh (no local copy)."""

    def __init__(self, host: str, root: str):
        self.host, self.rootp = host, root.rstrip("/")
        self.where = f"{host}:{self.rootp}"

    def _ssh(self, cmd: str, stdin: str | None = None) -> str:
        r = subprocess.run(["ssh", self.host, cmd], input=stdin, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"ssh {self.host} {cmd!r}: rc={r.returncode} {r.stderr[-2000:]}")
        return r.stdout

    def path(self, name: str) -> str:
        return f"{self.rootp}/{name}" if name else self.rootp

    def mkdir(self, name: str = "") -> None:
        self._ssh(f"mkdir -p {shlex.quote(self.path(name))}")

    def exists(self, name: str) -> bool:
        return self._ssh(f"test -e {shlex.quote(self.path(name))} && echo y || echo n").strip().endswith("y")

    def read_text(self, name: str) -> str | None:
        p = shlex.quote(self.path(name))
        out = self._ssh(f"if test -e {p}; then echo EXISTS; cat {p}; fi")
        i = out.find("EXISTS\n")
        return out[i + 7:] if i >= 0 else None

    def write_text(self, name: str, text: str) -> None:
        p = shlex.quote(self.path(name))
        self._ssh(f"mkdir -p $(dirname {p}) && cat > {p}.tmp$$ && mv {p}.tmp$$ {p}", stdin=text)

    def rename(self, src: str, dst: str) -> None:
        d = shlex.quote(self.path(dst))
        self._ssh(f"mkdir -p $(dirname {d}) && mv {shlex.quote(self.path(src))} {d}")

    def info(self, name: str, want_ids: bool = False) -> dict:
        out = self._ssh(f"python3 - {shlex.quote(self.path(name))} {int(want_ids)}", stdin=_REMOTE_INFO)
        return json.loads(out.strip().splitlines()[-1])

    def open_append(self, name: str):
        p = shlex.quote(self.path(name))
        proc = subprocess.Popen(["ssh", self.host, f"mkdir -p $(dirname {p}) && cat >> {p}"],
                                stdin=subprocess.PIPE, text=True, encoding="utf-8")
        return _ProcWriter(proc)


class _ProcWriter:
    def __init__(self, proc):
        self.proc = proc

    def write(self, s: str) -> None:
        self.proc.stdin.write(s)

    def flush(self) -> None:
        self.proc.stdin.flush()

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"remote append failed: rc={self.proc.returncode}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------- manifest


def load_manifest(store) -> dict:
    text = store.read_text(MANIFEST)
    return json.loads(text) if text else {"files": {}}


def record(store, name: str, entry: dict) -> None:
    man = load_manifest(store)
    man["files"][f"{name}.jsonl"] = entry
    man["updated"] = dt.datetime.now().isoformat(timespec="seconds")
    store.write_text(MANIFEST, json.dumps(man, indent=1, sort_keys=True) + "\n")


def code_stamp() -> str | None:
    p = ROOT / "SYNC_STAMP"
    if p.exists():
        return p.read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or None
    except OSError:
        return None


def _complete(store, name: str, n: int, man: dict, extra: dict) -> bool:
    """True if <name>.jsonl holds n records (recorded in the manifest if it was not)."""
    info = store.info(f"{name}.jsonl")
    if not info["exists"]:
        return False
    if info["lines"] != n:
        old = f"_old/{name}.{dt.datetime.now():%Y%m%d_%H%M%S}.jsonl"
        log(f"{name}.jsonl has {info['lines']} records, target {n}: moved to {old}, rebuilding")
        store.rename(f"{name}.jsonl", old)
        return False
    prev = man["files"].get(f"{name}.jsonl")
    if prev and prev.get("sha256") == info["sha256"]:
        log(f"{name}.jsonl complete ({n}), unchanged since {prev.get('built_at')}")
        return True
    log(f"{name}.jsonl complete ({n}); recorded in the manifest (built before it)")
    record(store, name, {**extra, **{k: info[k] for k in ("lines", "bytes", "sha256")}, "adopted": True,
                         "recorded_at": dt.datetime.now().isoformat(timespec="seconds")})
    return True


# --------------------------------------------------------------------------- tool


def build_tool(out: str, py: str, only: list[str] | None = None, items: dict | None = None,
               runner=subprocess.run) -> dict:
    items = items or TOOL_ITEMS
    store = LocalStore(out)
    store.mkdir()
    man = load_manifest(store)
    done = {}
    for name, spec in items.items():
        if only and name not in only:
            continue
        n, seed, chunks = spec["n"], spec["seed"], spec["chunks"]
        extra = {"generator": "tool_traces.py " + " ".join(spec["cmd"]), "n": n, "seed": seed, "chunks": chunks,
                 "chunk_seeds": [chunk_seed(seed, chunks, c) for c in range(chunks)], "what": spec.get("what")}
        if _complete(store, name, n, man, extra):
            done[name] = "kept"
            continue
        parts = Path(out) / "_parts" / name
        parts.mkdir(parents=True, exist_ok=True)
        files = []
        for c, size in enumerate(chunk_sizes(n, chunks)):
            part = parts / f"c{c:03d}.jsonl"
            files.append(part)
            if part.exists() and _file_info(part)["lines"] == size:
                continue
            tmp = parts / f"c{c:03d}.jsonl.tmp"
            cmd = [py, str(ROOT / "scripts/posttrain/traces/tool_traces.py"), *spec["cmd"], "--n", str(size),
                   "--seed", str(chunk_seed(seed, chunks, c)), "--out", str(tmp)]
            t0 = time.time()
            r = runner(cmd, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"{name} chunk {c}: rc={r.returncode}\n{(r.stderr or '')[-3000:]}")
            got = _file_info(tmp)["lines"]
            if got != size:
                raise RuntimeError(f"{name} chunk {c}: {got} records, expected {size}")
            os.replace(tmp, part)
            log(f"{name} chunk {c + 1}/{chunks}: {size} records in {time.time() - t0:.0f}s")
        tmp = Path(out) / f"{name}.jsonl.part"
        with open(tmp, "wb") as fh:
            for part in files:
                fh.write(part.read_bytes())
        info = _file_info(tmp)
        if info["lines"] != n:
            raise RuntimeError(f"{name}: {info['lines']} records after concatenation, expected {n}")
        os.replace(tmp, Path(out) / f"{name}.jsonl")
        for part in files:
            part.unlink()
        record(store, name, {**extra, **{k: info[k] for k in ("lines", "bytes", "sha256")}, "adopted": False,
                             "code": code_stamp(), "built_at": dt.datetime.now().isoformat(timespec="seconds")})
        log(f"{name}.jsonl: {n} records, {info['bytes'] / 1e6:.1f} MB")
        done[name] = "built"
    return done


# --------------------------------------------------------------------------- longctx


def build_longctx(store, spec: dict | None = None, fetch=None, flush_every: int = 10) -> str:
    spec = {**LONGCTX, **(spec or {})}
    name, n = spec["name"], spec["n"]
    store.mkdir()
    man = load_manifest(store)
    keys = ("repo", "revision", "lang", "files", "rounds", "min_tokens", "max_tokens", "min_edu", "seed")
    extra = {"generator": "longctx.fetch_finepdfs_docs", "n": n, "licence": spec["licence"],
             **{k: spec[k] for k in keys}}
    if _complete(store, name, n, man, extra):
        return "kept"
    part = f"{name}.jsonl.part"
    info = store.info(part, want_ids=True)
    seen = set(info.get("ids") or [])
    log(f"{name}: {len(seen)} docs already in {store.where}/{part}, fetching {n - len(seen)}")
    if fetch is None:
        sys.path.insert(0, str(ROOT))
        from oellm_autoexp.traces.synth.longctx import fetch_finepdfs_docs as fetch
    got, tokens, t0 = len(seen), 0, time.time()
    if got < n:
        with store.open_append(part) as fh:
            for doc in fetch(spec["lang"], n - got, spec["min_tokens"], spec["max_tokens"], spec["min_edu"],
                             spec["files"], spec["seed"], repo=spec["repo"], revision=spec["revision"],
                             rounds=spec["rounds"], skip_ids=seen):
                fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
                got += 1
                tokens += int(doc.get("token_count") or 0)
                if got % flush_every == 0:
                    fh.flush()
                    log(f"{name}: {got}/{n} docs ({tokens / 1e6:.1f}M tokens this run, {time.time() - t0:.0f}s)")
    info = store.info(part)
    if info["lines"] < n:
        raise RuntimeError(f"{name}: only {info['lines']} of {n} docs (more files / rounds needed); "
                           f"rerun to continue")
    store.rename(part, f"{name}.jsonl")
    record(store, name, {**extra, **{k: info[k] for k in ("lines", "bytes", "sha256")}, "adopted": False,
                         "code": code_stamp(), "built_at": dt.datetime.now().isoformat(timespec="seconds")})
    log(f"{name}.jsonl: {info['lines']} docs, {info['bytes'] / 1e6:.1f} MB")
    return "built"


# --------------------------------------------------------------------------- cli


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tool")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--py", default=sys.executable, help="python for the tool_traces.py subprocesses")
    p.add_argument("--only", nargs="+", choices=sorted(TOOL_ITEMS))
    p = sub.add_parser("longctx")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--remote", default=None, help="ssh host holding --out (e.g. marenostrum_new); none = local")
    p.add_argument("--n", type=int, default=LONGCTX["n"])
    for k in ("repo", "revision", "lang"):
        p.add_argument(f"--{k}", default=LONGCTX[k])
    for k in ("files", "rounds", "seed", "min_tokens", "max_tokens"):
        p.add_argument(f"--{k.replace('_', '-')}", dest=k, type=int, default=LONGCTX[k])
    p.add_argument("--min-edu", dest="min_edu", type=float, default=LONGCTX["min_edu"])
    p = sub.add_parser("status")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--remote", default=None)
    a = ap.parse_args(argv)
    log(f"synthgen_items {a.cmd} -> {(a.remote + ':') if getattr(a, 'remote', None) else ''}{a.out}")
    if a.cmd == "tool":
        print(json.dumps(build_tool(a.out, a.py, a.only)))
    elif a.cmd == "longctx":
        store = SshStore(a.remote, a.out) if a.remote else LocalStore(a.out)
        spec = {k: getattr(a, k) for k in ("n", "repo", "revision", "lang", "files", "rounds", "seed",
                                            "min_tokens", "max_tokens", "min_edu")}
        print(build_longctx(store, spec))
    else:
        store = SshStore(a.remote, a.out) if a.remote else LocalStore(a.out)
        print(json.dumps(load_manifest(store), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
