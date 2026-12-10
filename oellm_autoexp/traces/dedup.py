"""Exact and near-duplicate removal (MinHash + LSH banding, numpy only).

Exact: the normalized-text key (schema.text_key). Near: character 5-gram shingles (word
shingles are too coarse for short math prompts that differ in one number -- those are kept on
purpose: a changed number is a different problem) -> ``num_perm`` MinHash values from a
universal hash family -> ``bands`` x ``rows`` LSH buckets; candidate pairs are confirmed by
the estimated Jaccard >= ``threshold`` and connected components keep one member: the one
with the highest ``priority`` (e.g. a verifiable source over a chat one), then the first.

Cost: ~20-40 k prompts/s per core for 128 permutations on ~500-character prompts; 5M
prompts are ~3-4 min on 32 cores (process pool over chunks) [est.]. Memory: 128 x uint32 per
item (5M items: 2.6 GB) -- run per domain if needed.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Sequence

import numpy as np

from .schema import PoolItem, normalize_text, text_key

_P = np.uint64((1 << 61) - 1)


def _perm_params(num_perm: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
    return a, b


def shingles(text: str, k: int = 5) -> np.ndarray:
    t = normalize_text(text)
    if len(t) < k:
        t = t.ljust(k)
    grams = {t[i:i + k] for i in range(len(t) - k + 1)}
    # 32-bit fnv-like hashes of the shingles (deterministic across processes)
    out = np.empty(len(grams), np.uint64)
    for j, g in enumerate(grams):
        h = 2166136261
        for ch in g.encode("utf-8"):
            h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
        out[j] = h
    return out


def minhash(text: str, a: np.ndarray, b: np.ndarray, k: int = 5) -> np.ndarray:
    s = shingles(text, k)
    # (a * x + b) mod p on uint64 overflows for 61-bit a; use the 32-bit shingle and split a
    a_hi, a_lo = a >> np.uint64(32), a & np.uint64(0xFFFFFFFF)
    x = s[:, None]
    with np.errstate(over="ignore"):
        v = ((a_hi[None, :] * x % _P) * np.uint64(1 << 32) % _P + a_lo[None, :] * x + b[None, :]) % _P
    return v.min(axis=0).astype(np.uint32)


def _chunk(args):
    texts, num_perm, seed, k = args
    a, b = _perm_params(num_perm, seed)
    return np.stack([minhash(t, a, b, k) for t in texts]) if texts else np.zeros((0, num_perm), np.uint32)


def signatures(texts: Sequence[str], num_perm: int = 128, seed: int = 1, k: int = 5,
               workers: int = 1, chunk: int = 2000) -> np.ndarray:
    jobs = [(list(texts[i:i + chunk]), num_perm, seed, k) for i in range(0, len(texts), chunk)]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_chunk, jobs))
    else:
        parts = [_chunk(j) for j in jobs]
    return np.concatenate(parts) if parts else np.zeros((0, num_perm), np.uint32)


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def near_duplicate_groups(sigs: np.ndarray, bands: int = 16, threshold: float = 0.8) -> list[list[int]]:
    n, num_perm = sigs.shape
    if num_perm % bands:
        raise ValueError("num_perm must be divisible by bands")
    rows = num_perm // bands
    uf = _UF(n)
    for bnd in range(bands):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        part = np.ascontiguousarray(sigs[:, bnd * rows:(bnd + 1) * rows])
        for i in range(n):
            buckets[part[i].tobytes()].append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            head = members[0]
            for j in members[1:]:
                if uf.find(head) == uf.find(j):
                    continue
                if float((sigs[head] == sigs[j]).mean()) >= threshold:
                    uf.union(head, j)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def default_text(it: PoolItem) -> str:
    """The prompt; for agentic tasks plus the workspace and verifier (synthetic tool tasks share prompt
    templates and differ only in their files / expected end state)."""
    if it.task:
        import json

        extra = {k: it.task.get(k) for k in ("workspace", "verifier", "mock_api") if it.task.get(k)}
        return it.user_text() + "\n" + json.dumps(extra, sort_keys=True, ensure_ascii=False)[:20000]
    return it.user_text()


def dedup(items: Sequence[PoolItem], threshold: float = 0.8, num_perm: int = 128, bands: int = 16,
          priority: Callable[[PoolItem], float] | None = None, workers: int = 1,
          text_fn: Callable[[PoolItem], str] | None = None) -> tuple[list[PoolItem], dict]:
    """Exact then near-duplicate removal. Returns (kept items, stats); the kept representative
    of a group records ``meta.dup_of`` of nobody and ``meta.n_dups`` = removed members."""
    text_fn = text_fn or default_text
    prio = priority or (lambda it: 0.0)
    # exact
    best: dict[str, int] = {}
    for i, it in enumerate(items):
        k = text_key(text_fn(it))
        j = best.get(k)
        if j is None or prio(it) > prio(items[j]):
            best[k] = i
    exact_kept = sorted(best.values())
    n_exact = len(items) - len(exact_kept)
    stage1 = [items[i] for i in exact_kept]
    # near
    sigs = signatures([text_fn(it) for it in stage1], num_perm=num_perm, workers=workers)
    drop: set[int] = set()
    for g in near_duplicate_groups(sigs, bands=bands, threshold=threshold):
        keep = max(g, key=lambda i: (prio(stage1[i]), -i))
        stage1[keep].meta["n_dups"] = stage1[keep].meta.get("n_dups", 0) + len(g) - 1
        drop.update(i for i in g if i != keep)
    kept = [it for i, it in enumerate(stage1) if i not in drop]
    return kept, {"items": len(items), "exact_dups": n_exact, "near_dups": len(drop),
                  "kept": len(kept), "threshold": threshold}
