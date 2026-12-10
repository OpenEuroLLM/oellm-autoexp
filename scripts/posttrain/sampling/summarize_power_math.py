#!/usr/bin/env python
"""Summarise power_sample_math.py results: accuracy, pass@k, majority@k, token cost, equal-budget view.

    python scripts/posttrain/sampling/summarize_power_math.py results.jsonl [--markdown]

Only problems that have every method's full sample count are used (chunked runs may stop mid-way).
Equal budget: one power sample costs C_power sampled tokens (proposals included); a standard method gets
n = round(C_power / C_std) samples per power sample, scored as maj@n (no verifier) and pass@n (oracle
verifier, i.e. best-of-n with a perfect checker).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from statistics import mean


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al. 2021) from n samples with c correct."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def majority_at_k(rows: list[dict], k: int, n_draws: int = 200, seed: int = 0) -> float:
    """Expected majority-vote accuracy over random size-k subsets (ties: uniform among the top answers)."""
    import random

    rng = random.Random(seed)
    if k >= len(rows):
        draws = [rows]
    else:
        draws = [rng.sample(rows, k) for _ in range(n_draws)]
    acc = 0.0
    for d in draws:
        votes = collections.Counter(r["pred"] for r in d if r["pred"] is not None)
        if not votes:
            continue
        top = max(votes.values())
        winners = [a for a, v in votes.items() if v == top]
        correct = {r["pred"] for r in d if r["correct"]}
        acc += sum(w in correct for w in winners) / len(winners)
    return acc / len(draws)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()
    rows = []
    for f in args.files:
        with open(f) as fh:
            rows += [json.loads(x) for x in fh if x.strip()]
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[r["method"]][r["idx"]].append(r)
    k_full = {m: max(len(v) for v in d.values()) for m, d in by.items()}
    probs = set.intersection(*(set(i for i, v in d.items() if len(v) == k_full[m]) for m, d in by.items()))
    probs = sorted(probs)
    print(f"{len(probs)} problems with all samples; samples/problem: {k_full}")
    stats = {}
    for m in by:
        rs = [r for i in probs for r in by[m][i]]
        k = k_full[m]
        st = {
            "k": k,
            "acc": float(mean(r["correct"] for r in rs)),
            "gen_tok": mean(r["gen_tokens"] for r in rs),
            "total_tok": mean(r["total_tokens"] for r in rs),
            "wall": mean(r["wall"] for r in rs),
            "eos": float(mean(r["eos"] for r in rs)),
        }
        for kk in sorted({1, 2, 4, 8, 16} & set(range(1, k + 1))):
            st[f"pass@{kk}"] = float(mean(pass_at_k(k, sum(r["correct"] for r in by[m][i]), kk) for i in probs))
            st[f"maj@{kk}"] = float(mean(majority_at_k(by[m][i], kk) for i in probs))
        if m == "power":
            st["acceptance"] = mean(r["acceptance"] for r in rs)
        stats[m] = st
    order = [m for m in ("greedy", "lowtemp", "temp1", "power") if m in stats]
    cols = ["k", "acc", "pass@2", "pass@4", "pass@8", "maj@4", "maj@8", "gen_tok", "total_tok", "wall", "eos"]
    sep = " | " if args.markdown else "  "
    print(sep.join(["method"] + cols))
    for m in order:
        st = stats[m]
        cells = [m] + [f"{st[c]:.3f}" if isinstance(st.get(c), float) and c not in ("gen_tok", "total_tok", "wall")
                       else (f"{st[c]:.0f}" if c in ("gen_tok", "total_tok") and c in st else
                             (f"{st[c]:.1f}" if c == "wall" else str(st.get(c, "-")))) for c in cols]
        print(sep.join(cells))
    if "power" in stats:
        cp = stats["power"]["total_tok"]
        print(f"power: acceptance {stats['power']['acceptance']:.3f}, cost {cp:.0f} tokens/sample")
        for m in ("temp1", "lowtemp"):
            if m not in stats:
                continue
            n = max(1, round(cp / stats[m]["total_tok"]))
            k = stats[m]["k"]
            nn = min(n, k)
            pa = float(mean(pass_at_k(k, sum(r["correct"] for r in by[m][i]), nn) for i in probs))
            mj = float(mean(majority_at_k(by[m][i], nn) for i in probs))
            note = "" if n <= k else f" (budget allows {n}, only {k} drawn)"
            print(f"equal budget vs {m}: n={nn}{note}: maj@{nn} {mj:.3f}, pass@{nn} (oracle best-of-n) {pa:.3f} "
                  f"vs power acc {stats['power']['acc']:.3f}")


if __name__ == "__main__":
    main()
