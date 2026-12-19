"""Semantic breadth of generated prompts: embeddings, breadth metrics, clustering and the export-time
``SemanticDedupStep`` (docs/nucleus_hybrid_posttraining/semantic_breadth.md).

The lexical filters (facet combinatorics, hash-rank selection, MinHash near-dup on items and on written prompts,
decontamination) do not see the same problem reworded. This module measures and caps that:

* :class:`EmbedderConfig` / :func:`make_embedder`: ``hf`` = a sentence-embedding model through ``transformers``
  (mean pooling, L2-normalized; default ``paraphrase-multilingual-MiniLM-L12-v2``, Apache-2.0, 50+ languages,
  paraphrase-trained, so a cosine of 0.85-0.9 means "the same request reworded"); ``hash`` = character-trigram
  feature hashing (CPU, no model: tests and dry runs);
* :func:`breadth`: pairwise / nearest-neighbour cosine statistics, the share of items whose nearest neighbour is above
  a threshold, connected components ("clusters") at thresholds, and the Vendi score (effective number of distinct
  items); :func:`matched_breadth` averages them over subsamples of a common size, because every NN statistic grows
  with n (compare sets only at equal n);
* :func:`kmeans` (spherical, torch on GPU when available, numpy otherwise; centroids fit on a sample, assignment
  streamed) and :func:`semantic_dedup`: inside each cluster an item is dropped when a higher-priority item of the same
  cluster is more similar than ``threshold`` (SemDeDup's rule), optionally followed by a per-cluster cap;
* :func:`dedup_files`: the work of ``semdedup.SemanticDedupStep`` (plan scope, after ``NearDupStep``; the step and
  its config live in ``semdedup.py`` without numpy, because the fleet driver's env has none): embeds the first user
  turn of the kept records of the selected tasks, clusters, drops (``near_dup``, ``meta.semantic_dup = {of, sim,
  cluster, why}``) and logs cluster-density stats (sizes, the densest clusters with examples and their dominant facet
  combinations).
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .semdedup import EmbedderConfig



# --------------------------------------------------------------------------- embedder


class HashEmbedder:
    """Character-trigram feature hashing (signed), L2-normalized: lexical, deterministic, no model."""

    def __init__(self, cfg: EmbedderConfig) -> None:
        self.dim = int(cfg.dim)

    def name(self) -> str:
        return f"hash{self.dim}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            s = " " + " ".join(str(t).lower().split()) + " "
            for j in range(max(1, len(s) - 2)):
                h = int.from_bytes(hashlib.blake2b(s[j:j + 3].encode(), digest_size=8).digest(), "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _normalize(out)


class HFEmbedder:
    """A ``transformers`` encoder with mean / CLS pooling (sentence-transformers models without the package)."""

    def __init__(self, cfg: EmbedderConfig) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.cfg = cfg
        dev = cfg.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = dev
        self.tok = AutoTokenizer.from_pretrained(cfg.model)
        model = AutoModel.from_pretrained(cfg.model)
        if cfg.fp16 and dev.startswith("cuda"):
            model = model.half()
        self.model = model.to(dev).eval()
        self.torch = torch

    def name(self) -> str:
        return os.path.basename(str(self.cfg.model).rstrip("/"))

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        outs = []
        bs = int(self.cfg.batch_size)
        # longest first: less padding per batch; restored order below
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        with torch.inference_mode():
            for s in range(0, len(order), bs):
                idx = order[s:s + bs]
                batch = [self.cfg.prefix + str(texts[i]) for i in idx]
                enc = self.tok(batch, padding=True, truncation=True, max_length=int(self.cfg.max_length),
                               return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state
                if self.cfg.pooling == "cls":
                    v = h[:, 0]
                else:
                    m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                    v = (h * m).sum(1) / m.sum(1).clamp(min=1)
                outs.append(v.float().cpu().numpy())
        emb = np.concatenate(outs) if outs else np.zeros((0, 1), np.float32)
        res = np.empty_like(emb)
        res[np.array(order, dtype=np.int64)] = emb
        return _normalize(res)


def make_embedder(cfg: EmbedderConfig | None = None):
    cfg = cfg or EmbedderConfig()
    if cfg.kind == "hash":
        return HashEmbedder(cfg)
    if cfg.kind == "hf":
        return HFEmbedder(cfg)
    raise ValueError(f"EmbedderConfig.kind must be hf | hash, got {cfg.kind!r}")


def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


# --------------------------------------------------------------------------- breadth metrics


def _components(sim: np.ndarray, t: float) -> np.ndarray:
    """Connected components of the graph ``sim > t`` (single linkage): label per item."""
    n = len(sim)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ii, jj = np.nonzero(np.triu(sim > t, 1))
    for a, b in zip(ii.tolist(), jj.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(a) for a in range(n)])


def vendi(emb: np.ndarray) -> float:
    """Vendi score (Friedman & Dieng 2023) with the cosine kernel clipped at 0: the effective number of distinct
    items (1 = all identical, n = all orthogonal)."""
    n = len(emb)
    if n == 0:
        return 0.0
    k = np.clip(emb @ emb.T, 0.0, None) / n
    w = np.linalg.eigvalsh(k)
    w = w[w > 1e-12]
    return float(np.exp(-(w * np.log(w)).sum()))


def breadth(emb: np.ndarray, thresholds: Sequence[float] = (0.8, 0.85, 0.9, 0.95)) -> dict:
    """Breadth statistics of one set of L2-normalized embeddings (n x d; full pairwise matrix, n <= ~20k)."""
    n = len(emb)
    if n < 2:
        return {"n": n}
    sim = emb @ emb.T
    iu = np.triu_indices(n, 1)
    pair = sim[iu]
    np.fill_diagonal(sim, -1.0)
    nn = sim.max(1)
    out = {"n": n,
           "pair_mean": round(float(pair.mean()), 4),
           "pair_p50": round(float(np.percentile(pair, 50)), 4),
           "pair_p90": round(float(np.percentile(pair, 90)), 4),
           "pair_p99": round(float(np.percentile(pair, 99)), 4),
           "nn_mean": round(float(nn.mean()), 4),
           "nn_p50": round(float(np.percentile(nn, 50)), 4),
           "nn_p90": round(float(np.percentile(nn, 90)), 4),
           "vendi": round(vendi(emb), 2)}
    out["vendi_frac"] = round(out["vendi"] / n, 4)
    for t in thresholds:
        out[f"nn_gt_{t}"] = round(float((nn > t).mean()), 4)
        comp = _components(sim, t)
        out[f"clusters_{t}"] = int(len(set(comp.tolist())))
        out[f"cluster_frac_{t}"] = round(out[f"clusters_{t}"] / n, 4)
    return out


def matched_breadth(emb: np.ndarray, n: int, reps: int = 20, seed: int = 0,
                    thresholds: Sequence[float] = (0.8, 0.85, 0.9, 0.95)) -> dict:
    """:func:`breadth` averaged over ``reps`` random subsamples of size ``n`` (one pass when the set has exactly n);
    ``sd_<key>`` = the spread over the subsamples."""
    if len(emb) < n:
        return {"n": len(emb), "too_small": True}
    rng = np.random.default_rng(seed)
    runs = []
    for r in range(reps if len(emb) > n else 1):
        idx = rng.choice(len(emb), n, replace=False) if len(emb) > n else np.arange(n)
        runs.append(breadth(emb[idx], thresholds))
    keys = [k for k in runs[0] if k != "n"]
    out = {"n": n, "reps": len(runs)}
    for k in keys:
        v = np.array([r[k] for r in runs], float)
        out[k] = round(float(v.mean()), 4)
        if len(runs) > 1:
            out[f"sd_{k}"] = round(float(v.std()), 4)
    return out


# --------------------------------------------------------------------------- clustering + dedup


def _torch_device():
    try:
        import torch

        return torch, ("cuda" if torch.cuda.is_available() else "cpu")
    except ImportError:            # pragma: no cover - numpy path
        return None, "cpu"


def kmeans(emb: np.ndarray, k: int, iters: int = 20, seed: int = 0, fit_sample: int = 200_000,
           batch: int = 65_536) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means: centroids fit on a sample of at most ``fit_sample`` points (k-means++-lite init: random
    distinct points), then every point assigned in batches. Returns (labels, centroids)."""
    n = len(emb)
    k = max(1, min(int(k), n))
    rng = np.random.default_rng(seed)
    fit = emb[rng.choice(n, min(n, fit_sample), replace=False)] if n > fit_sample else emb
    cent = fit[rng.choice(len(fit), k, replace=False)].copy()
    torch, dev = _torch_device()

    def assign(x, c):
        if torch is not None:
            xt = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
            ct = torch.from_numpy(np.ascontiguousarray(c)).to(dev)
            labs = []
            for s in range(0, len(xt), batch):
                labs.append((xt[s:s + batch] @ ct.T).argmax(1).cpu().numpy())
            return np.concatenate(labs) if labs else np.zeros(0, np.int64)
        return np.concatenate([(x[s:s + batch] @ c.T).argmax(1) for s in range(0, len(x), batch)])

    for _ in range(int(iters)):
        lab = assign(fit, cent)
        new = np.zeros_like(cent)
        np.add.at(new, lab, fit)
        cnt = np.bincount(lab, minlength=k)
        empty = cnt == 0
        if empty.any():                       # re-seed empty clusters with random points
            new[empty] = fit[rng.choice(len(fit), int(empty.sum()), replace=False)]
        cent = _normalize(new)
    return assign(emb, cent).astype(np.int64), cent


def semantic_dedup(emb: np.ndarray, rank: np.ndarray, *, k: int, threshold: float = 0.9, max_per_cluster: int = 0,
                   cap_factor: float = 0.0, seed: int = 0, block: int = 4096) -> tuple[np.ndarray, dict]:
    """Drop decisions for one pool of items.

    ``rank``: priority per item (lower = kept first, e.g. a hash rank). Inside each k-means cluster an item is a
    duplicate when a higher-priority item of the same cluster has cosine > ``threshold`` (SemDeDup). Then a cluster
    keeps at most ``max_per_cluster`` (> 0) or ``ceil(cap_factor x median survivors per cluster)`` (> 0) survivors by
    priority. Returns (info per item: -1 = kept, else index of the item it duplicates / -2 = cap; dict of stats with
    ``labels``, ``sim``)."""
    n = len(emb)
    labels, cent = kmeans(emb, k, seed=seed) if n else (np.zeros(0, np.int64), np.zeros((0, emb.shape[1])))
    of = np.full(n, -1, np.int64)
    best = np.zeros(n, np.float32)
    for c in np.unique(labels):
        mem = np.flatnonzero(labels == c)
        mem = mem[np.argsort(rank[mem], kind="stable")]
        e = emb[mem]
        for s in range(1, len(mem), block):
            rows = e[s:s + block]
            sims = rows @ e[: s + len(rows)].T                         # vs every member up to this block's end
            col = np.arange(s + len(rows))
            sims[col[None, :] >= (s + np.arange(len(rows)))[:, None]] = -2.0   # only higher-priority members
            j = sims.argmax(1)
            v = sims[np.arange(len(rows)), j]
            dup = v > threshold
            of[mem[s:s + len(rows)][dup]] = mem[j[dup]]
            best[mem[s:s + len(rows)]] = v
    survivors = collections.Counter(labels[of == -1].tolist())
    cap = int(max_per_cluster or 0)
    if not cap and cap_factor and survivors:
        cap = int(math.ceil(cap_factor * float(np.median(list(survivors.values())))))
    capped = 0
    if cap:
        for c, cnt in survivors.items():
            if cnt <= cap:
                continue
            mem = np.flatnonzero((labels == c) & (of == -1))
            mem = mem[np.argsort(rank[mem], kind="stable")]
            of[mem[cap:]] = -2
            capped += len(mem) - cap
    sizes = np.bincount(labels, minlength=len(cent)) if n else np.zeros(0, np.int64)
    st = {"items": int(n), "clusters": int(len(cent)), "dup": int((of >= 0).sum()), "capped": int(capped),
          "cap": cap, "threshold": threshold,
          "cluster_size": {"p50": float(np.percentile(sizes, 50)) if n else 0,
                           "p90": float(np.percentile(sizes, 90)) if n else 0,
                           "max": int(sizes.max()) if n else 0}}
    return of, {"stats": st, "labels": labels, "nn_sim": best}


def density_report(texts: Sequence[str], labels: np.ndarray, emb: np.ndarray, facets: Sequence[str] | None = None,
                   top: int = 10, examples: int = 3) -> list[dict]:
    """The ``top`` densest clusters (mean cosine to the centroid, clusters with >= 3 members): size, density, the
    dominant facet combinations and example texts."""
    out = []
    for c in np.unique(labels):
        mem = np.flatnonzero(labels == c)
        if len(mem) < 3:
            continue
        cen = emb[mem].mean(0)
        cen /= max(np.linalg.norm(cen), 1e-12)
        dens = float((emb[mem] @ cen).mean())
        out.append((dens, int(c), mem))
    out.sort(key=lambda x: -x[0])
    rep = []
    for dens, c, mem in out[:top]:
        fac = collections.Counter(facets[i] for i in mem).most_common(3) if facets is not None else []
        rep.append({"cluster": c, "size": int(len(mem)), "density": round(dens, 4),
                    "facets": [[f, n] for f, n in fac],
                    "examples": [str(texts[i])[:240] for i in mem[:examples]]})
    return rep


# --------------------------------------------------------------------------- the export step


def facet_key(d: dict) -> str:
    """``task x domain`` of a record's spec (meta.spec), else its task / generator name."""
    s = (d.get("meta") or {}).get("spec") or {}
    if s.get("task") or s.get("category"):
        return f"{s.get('task') or s.get('category')} x {s.get('domain') or s.get('framing') or s.get('topic') or '-'}"
    return str(d.get("gen") or d.get("generator") or "-")


def _read_prompts(path: Path) -> tuple[list[int], list[str], list[str], list[str]]:
    from .neardup import record_prompt

    offs, ids, texts, facets = [], [], [], []
    with open(path, "rb") as fh:
        while True:
            off = fh.tell()
            line = fh.readline()
            if not line:
                break
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not d.get("keep"):
                continue
            t = record_prompt(d)
            if not t:
                continue
            offs.append(off)
            ids.append(str(d.get("item_id") or d.get("id")))
            texts.append(t)
            facets.append(facet_key(d))
    return offs, ids, texts, facets


def rewrite_semantic(src: Path, dst: Path, drops: dict[int, dict]) -> int:
    """Copy ``src`` to ``dst`` (atomic); records at the given byte offsets are dropped (``near_dup``,
    ``meta.semantic_dup``)."""
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    n = 0
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            off = fi.tell()
            line = fi.readline()
            if not line:
                break
            info = drops.get(off)
            if info is not None:
                d = json.loads(line)
                d["keep"] = False
                d["drop"] = sorted(set(d.get("drop") or []) | {"near_dup"})
                d.setdefault("meta", {})["semantic_dup"] = info
                line = (json.dumps(d, ensure_ascii=False) + "\n").encode()
                n += 1
            fo.write(line)
    os.replace(tmp, dst)
    return n


def dedup_files(files: dict[str, Path], embedder, c) -> tuple[dict[str, dict[int, dict]], dict]:
    """Dedup one pool of tasks (``files``: task -> records, priority order; ``c``: SemanticDedupStepConfig).
    Returns ({task: {byte offset: drop info}}, stats)."""
    from oellm_autoexp.traces.schema import stable_hash

    offs, ids, texts, facets, task_of, rank = [], [], [], [], [], []
    for ti, (task, path) in enumerate(files.items()):
        o, i, t, f = _read_prompts(path)
        offs += o
        ids += i
        texts += t
        facets += f
        task_of += [task] * len(o)
        rank += [(ti << 56) | (stable_hash("semdedup", x) & ((1 << 56) - 1)) for x in i]
    drops: dict[str, dict[int, dict]] = {t: {} for t in files}
    if len(texts) < 2:
        return drops, {"items": len(texts)}
    emb = embedder.encode(texts)
    k = max(1, len(texts) // int(c.cluster_size))
    of, res = semantic_dedup(emb, np.array(rank, np.uint64), k=k, threshold=c.threshold,
                             max_per_cluster=c.max_per_cluster, cap_factor=c.cap_factor, seed=c.seed)
    labels, nn = res["labels"], res["nn_sim"]
    for j in np.flatnonzero(of != -1):
        why = "cap" if of[j] == -2 else "dup"
        info = {"why": why, "cluster": int(labels[j]), "sim": round(float(nn[j]), 4),
                "of": ids[int(of[j])] if why == "dup" else None}
        drops[task_of[j]][offs[j]] = info
    st = dict(res["stats"])
    st["embedder"] = embedder.name()
    st["dropped"] = {t: len(d) for t, d in drops.items()}
    st["records"] = dict(collections.Counter(task_of))
    st["nn_sim"] = {"p50": round(float(np.percentile(nn, 50)), 4), "p90": round(float(np.percentile(nn, 90)), 4),
                    "gt_threshold": round(float((nn > c.threshold).mean()), 4)}
    st["densest"] = density_report(texts, labels, emb, facets, top=int(c.top_clusters))
    fac_n = collections.Counter(facets)
    fac_drop = collections.Counter(facets[j] for j in np.flatnonzero(of != -1))
    st["facet_drop_rate"] = sorted(([f, fac_n[f], round(fac_drop[f] / fac_n[f], 3)] for f in fac_n
                                    if fac_n[f] >= 20), key=lambda x: -x[2])[: int(c.top_clusters)]
    return drops, st



def iter_texts(paths: Iterable[str], field_: str | None = None) -> Iterable[str]:
    """User prompts from record / item / chat files (helper of the probes)."""
    import gzip

    from .neardup import record_prompt

    for p in paths:
        op = gzip.open if str(p).endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = (d.get(field_) if field_ else None) or record_prompt(d) or d.get("prompt") or next(
                    (m.get("content") for m in d.get("messages") or [] if m.get("role") == "user"), None)
                if t:
                    yield str(t)


__all__ = ["make_embedder", "breadth", "matched_breadth", "vendi", "kmeans", "semantic_dedup", "density_report",
           "dedup_files", "rewrite_semantic", "iter_texts", "facet_key"]
