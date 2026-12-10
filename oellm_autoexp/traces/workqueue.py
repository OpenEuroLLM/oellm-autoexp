"""Shared-filesystem shard queue (GPFS-safe: claims are atomic renames, no locks).

    <work>/queue/pending/<shard>          empty marker files
    <work>/queue/running/<shard>@<owner>  claimed; mtime is the heartbeat
    <work>/queue/done/<shard>             finished
    <work>/queue/failed/<shard>           finished with failed items (queued again by init)

A worker claims by renaming pending/<shard> -> running/<shard>@<owner>; a claim whose
heartbeat is older than ``lease_s`` goes back to pending (the work it did is kept: every
stage's outputs are append-only per shard and resumed, so a re-run only does the rest).
"""

from __future__ import annotations

import os
import socket
import time
from pathlib import Path


class ShardQueue:
    def __init__(self, root: str | os.PathLike, owner: str | None = None, lease_s: float = 900.0):
        self.root = Path(root)
        self.owner = owner or f"{socket.gethostname()}.{os.getpid()}"
        self.lease_s = lease_s
        for d in ("pending", "running", "done", "failed"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def init(self, shards: list[str], reset: bool = False) -> int:
        """Queue shards that are neither done nor running (idempotent)."""
        done = {p.name for p in (self.root / "done").iterdir()}
        running = {p.name.split("@", 1)[0] for p in (self.root / "running").iterdir()}
        n = 0
        for s in shards:
            if "@" in s or "/" in s:
                raise ValueError(f"bad shard name {s}")
            if reset and s in done:
                (self.root / "done" / s).unlink()
                done.discard(s)
            if s in done or s in running:
                continue
            (self.root / "failed" / s).unlink(missing_ok=True)  # failed shards are queued again
            p = self.root / "pending" / s
            if not p.exists():
                p.touch()
                n += 1
        return n

    def _requeue_stale(self) -> None:
        now = time.time()
        for p in (self.root / "running").iterdir():
            try:
                if now - p.stat().st_mtime > self.lease_s:
                    shard = p.name.split("@", 1)[0]
                    os.replace(p, self.root / "pending" / shard)
            except FileNotFoundError:
                pass

    def claim(self) -> str | None:
        self._requeue_stale()
        for p in sorted((self.root / "pending").iterdir()):
            dst = self.root / "running" / f"{p.name}@{self.owner}"
            try:
                os.rename(p, dst)
            except (FileNotFoundError, OSError):
                continue  # someone else got it
            os.utime(dst)
            return p.name
        return None

    def heartbeat(self, shard: str) -> None:
        p = self.root / "running" / f"{shard}@{self.owner}"
        try:
            os.utime(p)
        except FileNotFoundError:
            pass

    def finish(self, shard: str, ok: bool = True) -> None:
        p = self.root / "running" / f"{shard}@{self.owner}"
        dst = self.root / ("done" if ok else "failed") / shard
        try:
            os.replace(p, dst)
        except FileNotFoundError:
            dst.touch()

    def release(self, shard: str) -> None:
        """Give a claimed shard back (worker shutting down)."""
        p = self.root / "running" / f"{shard}@{self.owner}"
        try:
            os.replace(p, self.root / "pending" / shard)
        except FileNotFoundError:
            pass

    def status(self) -> dict:
        return {d: sum(1 for _ in (self.root / d).iterdir()) for d in ("pending", "running", "done", "failed")}
