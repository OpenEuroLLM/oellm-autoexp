"""Diversity: k-means on normalized prompt embeddings, per-cluster caps, domain balancing.

* :func:`kmeans`: spherical k-means (cosine), k-means++ seeding on a sample, mini-batch
  updates; torch on GPU when available, numpy otherwise. 5M x 1024 embeddings, k = 20k,
  10 iterations: ~5-10 min on one H100 [est.]; on CPU use k <= 2k or the hash back end.
* :func:`cap_clusters`: at most ``cap`` items per cluster (dense topics -- e.g. thousands of
  near-identical "compute the sum of the arithmetic series" variants -- are thinned, rare
  topics are kept whole). Within a cluster the order is: harder first (difficulty label),
  then a seeded random order, so a cap keeps the most useful items.
* :func:`balance`: per-domain target shares of a total (a domain with too few items gives its
  remainder to the others in proportion).

Every item gets ``meta.cluster`` (id within its domain) and ``meta.cluster_size``.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

from .schema import PoolItem, stable_hash

_HARD_ORDER = {"unsolved": 0, "hard": 1, "medium": 2, "none": 3, "easy": 4}


def kmeans(x: np.ndarray, k: int, iters: int = 15, seed: int = 0, sample: int = 200_000,
           device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(centroids [k, d], labels [n]); x rows L2-normalized."""
    n = x.shape[0]
    k = max(1, min(k, n))
    try:
        import torch

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        X = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(dev)
        g = torch.Generator(device="cpu").manual_seed(seed)
        sub = X[torch.randperm(n, generator=g)[: min(n, sample)].to(dev)]
        # k-means++ on the sample (greedy: one candidate per step)
        C = sub[torch.randint(len(sub), (1,), generator=g).to(dev)]
        d2 = (1 - sub @ C.T).clamp_min(0).squeeze(1)
        for _ in range(1, k):
            p = (d2 / d2.sum().clamp_min(1e-12)).cpu()
            i = torch.multinomial(p + 1e-12, 1, generator=g).to(dev)
            C = torch.cat([C, sub[i]])
            d2 = torch.minimum(d2, (1 - sub @ sub[i].T).clamp_min(0).squeeze(1))
        bs = 65536
        for _ in range(iters):
            labels = torch.cat([(X[s:s + bs] @ C.T).argmax(1) for s in range(0, n, bs)])
            S = torch.zeros_like(C).index_add_(0, labels, X)
            cnt = torch.bincount(labels, minlength=k)
            empty = cnt == 0
            S[empty] = X[torch.randint(n, (int(empty.sum()),), generator=g).to(dev)]
            C = torch.nn.functional.normalize(S, dim=1)
        labels = torch.cat([(X[s:s + bs] @ C.T).argmax(1) for s in range(0, n, bs)])
        return C.cpu().numpy(), labels.cpu().numpy()
    except ImportError:  # pragma: no cover - torch is in every env we use
        rng = np.random.default_rng(seed)
        C = x[rng.choice(n, k, replace=False)]
        for _ in range(iters):
            labels = (x @ C.T).argmax(1)
            for j in range(k):
                m = labels == j
                C[j] = x[m].mean(0) if m.any() else x[rng.integers(n)]
            C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        return C, (x @ C.T).argmax(1)


def assign_clusters(items: Sequence[PoolItem], emb: np.ndarray, k_per_domain: Mapping[str, int] | int,
                    seed: int = 0, items_per_cluster: int | None = None, device: str | None = None) -> None:
    """k-means per domain; writes meta.cluster = "<domain>/<id>" and meta.cluster_size.
    ``items_per_cluster`` (e.g. 200) sets k = n / items_per_cluster when no k is given."""
    by_dom: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        by_dom[it.domain].append(i)
    for dom, idx in by_dom.items():
        if isinstance(k_per_domain, int):
            k = k_per_domain
        else:
            k = k_per_domain.get(dom) or 0
        if not k and items_per_cluster:
            k = max(1, len(idx) // items_per_cluster)
        k = max(1, min(k or 1, len(idx)))
        _c, lab = kmeans(emb[idx], k, seed=seed, device=device)
        sizes = np.bincount(lab, minlength=k)
        for j, i in enumerate(idx):
            items[i].meta["cluster"] = f"{dom}/{int(lab[j])}"
            items[i].meta["cluster_size"] = int(sizes[lab[j]])


def cap_clusters(items: Sequence[PoolItem], cap: int, seed: int = 0) -> tuple[list[PoolItem], dict]:
    groups: dict[str, list[PoolItem]] = defaultdict(list)
    for it in items:
        groups[it.meta.get("cluster", f"{it.domain}/0")].append(it)
    kept = []
    capped = 0
    for cid, members in groups.items():
        members.sort(key=lambda it: (_HARD_ORDER.get((it.meta.get("difficulty") or {}).get("label", "none"), 3),
                                     stable_hash(seed, it.id)))
        kept += members[:cap]
        capped += max(0, len(members) - cap)
    return kept, {"clusters": len(groups), "removed_by_cap": capped, "kept": len(kept), "cap": cap,
                  "largest": max((len(m) for m in groups.values()), default=0)}


def balance(items: Sequence[PoolItem], shares: Mapping[str, float], total: int, seed: int = 0
            ) -> tuple[list[PoolItem], dict]:
    """Sample ``total`` items with the given domain shares (domains not listed are dropped)."""
    by_dom: dict[str, list[PoolItem]] = defaultdict(list)
    for it in items:
        if it.domain in shares:
            by_dom[it.domain].append(it)
    s = sum(shares.values())
    want = {d: shares[d] / s * total for d in shares}
    take: dict[str, int] = {}
    remaining = total
    open_doms = set(shares)
    while open_doms and remaining > 0:
        w = sum(shares[d] for d in open_doms)
        changed = False
        for d in sorted(open_doms):
            q = int(round(shares[d] / w * remaining))
            if len(by_dom[d]) - take.get(d, 0) <= q:
                take[d] = len(by_dom[d])
                open_doms.discard(d)
                changed = True
        if not changed:
            for d in open_doms:
                take[d] = take.get(d, 0) + int(round(shares[d] / w * remaining))
            break
        remaining = total - sum(take.values())
    rng = random.Random(seed)
    out = []
    for d, n in take.items():
        pool = by_dom[d]
        out += pool if n >= len(pool) else rng.sample(pool, n)
    return out, {"want": {d: round(v) for d, v in want.items()}, "got": {d: min(take.get(d, 0), len(by_dom[d]))
                                                                        for d in shares}}
