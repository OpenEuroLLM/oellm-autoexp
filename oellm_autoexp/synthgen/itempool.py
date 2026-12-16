"""Building blocks of the large item pools (2T cooldown, docs/nucleus_hybrid_posttraining/cool2t_items.md).

Everything here is deterministic, process-parallel and memory-light, so that the builder
(``scripts/posttrain/traces/cool2t_items.py``) can run as many short worker processes (the MN5 login kills a process
after 300 s of CPU time):

* :class:`HashNgramIndex` -- decontamination index of word n-grams. Unlike ``traces.decontam.NgramIndex`` (word ids
  from a growing vocabulary, so one process must build it) every word is hashed on its own (blake2b, cached), so
  disjoint slices of the reference rows are indexed by separate processes and merged by concatenation + sort. The
  match rule is decontam's: longest run of consecutive matching windows (in words) and the fraction of matching
  windows; texts shorter than n words match on their exact canonical word sequence.
* :func:`minhash32` / :func:`band_keys` / :func:`neardup_labels` -- MinHash LSH near-duplicate detection over
  millions of prompts: char 5-gram shingles hashed in numpy, 128 uint32 permutations (multiply-shift), 16 bands of 8;
  candidate pairs from equal band keys are verified on the full signature (agreement >= threshold) and joined by a
  vectorized union-find (label propagation + pointer jumping, no scipy).
* :func:`shard_of` -- the fleet shard of an item id (= ``seeds.item_shard``), and :func:`apportion` (largest
  remainder) for per-shard targets of pre-sharded sources.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .seeds import item_shard

_M64 = np.uint64(0x9E3779B97F4A7C15)
_MASK32 = np.uint64(0xFFFFFFFF)


# --------------------------------------------------------------------------- text normalization


def canonical_words(text: str) -> list[str]:
    """decontam's canonical word stream: lower-cased, non-alphanumerics removed, empty dropped."""
    out = []
    for w in str(text).split():
        k = "".join(ch for ch in w.lower() if ch.isalnum())
        if k:
            out.append(k)
    return out


def norm_key(text: str) -> str:
    """Exact-duplicate key of a text: sha1 of the canonical words (case / punctuation / whitespace insensitive)."""
    return hashlib.sha1(" ".join(canonical_words(text)).encode("utf-8")).hexdigest()[:20]


_WCACHE: dict[str, int] = {}


def word_hashes(words: Sequence[str]) -> np.ndarray:
    out = np.empty(len(words), np.uint64)
    cache = _WCACHE
    for i, w in enumerate(words):
        h = cache.get(w)
        if h is None:
            h = int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest(), "little")
            if len(cache) < 4_000_000:
                cache[w] = h
        out[i] = h
    return out


def ngram_hashes(wh: np.ndarray, n: int) -> np.ndarray:
    """Polynomial rolling hash (mod 2^64) of every window of ``n`` word hashes."""
    m = len(wh) - n + 1
    if m <= 0:
        return np.empty(0, np.uint64)
    acc = np.zeros(m, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            acc = acc * _M64 + wh[j:j + m]
    return acc


def _seq_hash(wh: np.ndarray) -> int:
    with np.errstate(over="ignore"):
        acc = np.uint64(len(wh))
        for v in wh:
            acc = acc * _M64 + v
    return int(acc)


# --------------------------------------------------------------------------- decontamination index


class HashNgramIndex:
    """Sorted uint64 table of reference word n-grams (+ exact keys of short references), with owners."""

    def __init__(self, n: int = 13):
        self.n = int(n)
        self.table = np.empty(0, np.uint64)
        self.owner = np.empty(0, np.uint32)
        self.short = np.empty(0, np.uint64)
        self.short_owner = np.empty(0, np.uint32)
        self.names: dict[int, str] = {}

    @staticmethod
    def owner_id(name: str) -> int:
        return int.from_bytes(hashlib.blake2b(str(name).encode(), digest_size=4).digest(), "little")

    @classmethod
    def build(cls, texts: Iterable[tuple[str, str]], n: int = 13, min_words: int = 8) -> "HashNgramIndex":
        idx = cls(n)
        hs, os_, sh, so = [], [], [], []
        for name, text in texts:
            words = canonical_words(text)
            if len(words) < min_words:
                continue
            oid = cls.owner_id(name)
            idx.names[oid] = str(name)
            wh = word_hashes(words)
            if len(words) < n:
                sh.append(_seq_hash(wh))
                so.append(oid)
                continue
            h = ngram_hashes(wh, n)
            hs.append(h)
            os_.append(np.full(len(h), oid, np.uint32))
        if hs:
            h, o = np.concatenate(hs), np.concatenate(os_)
            order = np.argsort(h, kind="stable")
            idx.table, idx.owner = h[order], o[order]
        if sh:
            s, o = np.array(sh, np.uint64), np.array(so, np.uint32)
            order = np.argsort(s, kind="stable")
            idx.short, idx.short_owner = s[order], o[order]
        return idx

    @classmethod
    def merge(cls, parts: Sequence["HashNgramIndex"]) -> "HashNgramIndex":
        out = cls(parts[0].n if parts else 13)
        if not parts:
            return out
        for attr, oattr in (("table", "owner"), ("short", "short_owner")):
            h = np.concatenate([getattr(p, attr) for p in parts])
            o = np.concatenate([getattr(p, oattr) for p in parts])
            order = np.argsort(h, kind="stable")
            setattr(out, attr, h[order])
            setattr(out, oattr, o[order])
        for p in parts:
            out.names.update(p.names)
        return out

    def save(self, d: str | Path) -> None:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        for k in ("table", "owner", "short", "short_owner"):
            np.save(d / f"{k}.npy", getattr(self, k))
        (d / "meta.json").write_text(json.dumps({"n": self.n, "entries": int(self.table.size),
                                                 "short": int(self.short.size),
                                                 "names": {str(k): v for k, v in self.names.items()}}))

    @classmethod
    def load(cls, d: str | Path, mmap: bool = True) -> "HashNgramIndex":
        d = Path(d)
        meta = json.loads((d / "meta.json").read_text())
        idx = cls(int(meta["n"]))
        for k in ("table", "owner", "short", "short_owner"):
            setattr(idx, k, np.load(d / f"{k}.npy", mmap_mode="r" if mmap else None))
        idx.names = {int(k): v for k, v in meta["names"].items()}
        return idx

    def __len__(self) -> int:
        return int(self.table.size)

    def match(self, text: str, max_words: int = 200_000) -> dict:
        """``{"run": longest matching run in words, "frac": share of matching windows, "ref": owner name}``."""
        words = canonical_words(text)[:max_words]
        if len(words) < self.n:
            if len(words) < 8 or not self.short.size:
                return {"run": 0, "frac": 0.0, "ref": None}
            k = np.uint64(_seq_hash(word_hashes(words)))
            j = int(np.searchsorted(self.short, k))
            hit = j < self.short.size and self.short[j] == k
            return {"run": len(words) if hit else 0, "frac": float(hit),
                    "ref": self.names.get(int(self.short_owner[j])) if hit else None}
        h = ngram_hashes(word_hashes(words), self.n)
        if not self.table.size:
            return {"run": 0, "frac": 0.0, "ref": None}
        j = np.searchsorted(self.table, h).clip(max=self.table.size - 1)
        found = np.asarray(self.table[j]) == h
        if not found.any():
            return {"run": 0, "frac": 0.0, "ref": None}
        # longest run of consecutive True
        f = np.concatenate([[0], found.astype(np.int8), [0]])
        d = np.diff(f)
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        best = int((ends - starts).max())
        owners = np.asarray(self.owner[j[found]])
        vals, cnt = np.unique(owners, return_counts=True)
        return {"run": best + self.n - 1, "frac": float(found.mean()),
                "ref": self.names.get(int(vals[cnt.argmax()]))}


def contaminated(m: dict, min_run: int = 25, min_frac: float = 0.5) -> bool:
    return bool(m and (m["run"] >= min_run or (m["frac"] >= min_frac and m["run"] > 0)))


# --------------------------------------------------------------------------- MinHash LSH

NUM_PERM = 128
BANDS = 16


def _perm(num_perm: int = NUM_PERM, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2 ** 63, size=num_perm, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2 ** 63, size=num_perm, dtype=np.uint64)
    return a, b


_A, _B = _perm()


def shingles(text: str, k: int = 5, max_chars: int = 4000) -> np.ndarray:
    """Distinct char k-gram hashes (uint64) of the whitespace-normalized, lower-cased text."""
    t = " ".join(str(text).lower().split())[:max_chars]
    b = np.frombuffer(t.encode("utf-8", "replace"), np.uint8).astype(np.uint64)
    if b.size < k:
        b = np.concatenate([b, np.full(k - b.size, 32, np.uint64)])
    m = b.size - k + 1
    acc = np.zeros(m, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(k):
            acc = acc * np.uint64(1099511628211) + b[j:j + m]
    return np.unique(acc)


def minhash32(text: str) -> np.ndarray:
    """128 uint32 MinHash values (multiply-shift hashing of the shingle hashes)."""
    s = shingles(text)
    with np.errstate(over="ignore"):
        v = (s[:, None] * _A[None, :] + _B[None, :]) >> np.uint64(32)
    return v.min(axis=0).astype(np.uint32)


def band_keys(sig: np.ndarray, bands: int = BANDS) -> np.ndarray:
    """(..., bands) uint64 keys: each band's rows combined by multiply-xor."""
    sig = np.asarray(sig, np.uint64)
    r = sig.shape[-1] // bands
    s = sig.reshape(*sig.shape[:-1], bands, r)
    acc = np.full(s.shape[:-1], np.uint64(1469598103934665603))
    with np.errstate(over="ignore"):
        for j in range(r):
            acc = (acc ^ s[..., j]) * np.uint64(1099511628211)
        acc = acc + np.arange(bands, dtype=np.uint64) * _M64      # different bands never collide
    return acc


def _find(labels: np.ndarray) -> np.ndarray:
    while True:
        nxt = labels[labels]
        if np.array_equal(nxt, labels):
            return labels
        labels = nxt


def union_edges(n: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Connected-component labels (the smallest member index) of the graph (n nodes, edges u-v)."""
    labels = np.arange(n, dtype=np.int64)
    if not len(u):
        return labels
    u, v = np.asarray(u, np.int64), np.asarray(v, np.int64)
    while True:
        lu, lv = labels[u], labels[v]
        m = np.minimum(lu, lv)
        changed = (lu != m) | (lv != m)
        if not changed.any():
            return _find(labels)
        np.minimum.at(labels, lu, m)
        np.minimum.at(labels, lv, m)
        labels = _find(labels)


def neardup_labels(bands: np.ndarray, sigs: np.ndarray, threshold: float = 0.8,
                   batch: int = 2_000_000) -> tuple[np.ndarray, dict]:
    """Component labels of near-duplicates: rows sharing a band key are candidate pairs (consecutive rows of a
    bucket in sorted order), kept as edges when their signatures agree on >= ``threshold`` of the permutations."""
    n = bands.shape[0]
    us, vs, cand = [], [], 0
    for b in range(bands.shape[1]):
        col = np.asarray(bands[:, b])
        order = np.argsort(col, kind="stable")
        sc = col[order]
        eq = np.flatnonzero(sc[1:] == sc[:-1])
        if not eq.size:
            continue
        a, c = order[eq], order[eq + 1]
        cand += a.size
        for i in range(0, a.size, batch):
            aa, cc = a[i:i + batch], c[i:i + batch]
            agree = (np.asarray(sigs[aa]) == np.asarray(sigs[cc])).mean(axis=1)
            ok = agree >= threshold
            us.append(aa[ok])
            vs.append(cc[ok])
    u = np.concatenate(us) if us else np.empty(0, np.int64)
    v = np.concatenate(vs) if vs else np.empty(0, np.int64)
    labels = union_edges(n, u, v)
    return labels, {"candidate_pairs": int(cand), "edges": int(u.size),
                    "components_with_dups": int(np.unique(labels[labels != np.arange(n)]).size)}


# --------------------------------------------------------------------------- shards


def shard_of(item_id: str, shards: int) -> int:
    return item_shard(str(item_id), int(shards))


def apportion(total: int, counts: Sequence[int]) -> list[int]:
    """Split ``total`` over buckets proportionally to ``counts`` (largest remainder, ties by index), never more than
    a bucket holds; ``total`` >= sum(counts) gives the counts themselves."""
    counts = [int(c) for c in counts]
    s = sum(counts)
    if total >= s:
        return counts
    if total <= 0 or s == 0:
        return [0] * len(counts)
    raw = [total * c / s for c in counts]
    out = [int(r) for r in raw]
    rest = total - sum(out)
    for i in sorted(range(len(counts)), key=lambda i: (-(raw[i] - out[i]), i))[:rest]:
        out[i] += 1
    return out


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


__all__ = ["HashNgramIndex", "contaminated", "canonical_words", "norm_key", "minhash32", "band_keys",
           "neardup_labels", "union_edges", "shard_of", "apportion", "sha256_file", "NUM_PERM", "BANDS"]
