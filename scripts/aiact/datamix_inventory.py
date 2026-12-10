#!/usr/bin/env python3
"""Training-data inventory of the ambitious main run for the AI Act training-content summary.

Reads the MN5 data-mix report (unique tokens per source after decontamination) and the two opt81
phase blends (weight + shard path per line), and prints Markdown tables:

* per source: unique tokens, blend weight per phase, estimated tokens trained up to ``--steps``,
  and whether the source is "large" in the sense of the AI Office template, Section 2.1
  (> 3 % of the size of all publicly available datasets used, size after pre-processing);
* per category (web / code / math / multilingual / synthetic instruct / other);
* per language for the multilingual part (from the ``xxx_Xxxx`` path component).

Inputs live on MN5 under /gpfs/projects/ehpc533/users/korbip/hybrid_v019/data/ (copy them with scp,
the script only reads local files):

    datamix_v8ml_mn5_report.tsv
    datamix_v8ml_opt81_8k64k_stage1_mn5.txt   (phase 1, 8k context, steps 0 .. 23,691)
    datamix_v8ml_opt81_8k64k_stage2_mn5.txt   (phase 2, 64k context, from step 23,691)

Estimate: tokens trained per source = weight share in phase 1 x phase-1 tokens + weight share in
phase 2 x phase-2 tokens. Megatron's blended sampler follows the weights closely, so this is
accurate to well below a percent per source; the first ~100 steps ran the v8ml (not opt81)
weights, which is ignored here (0.4 % of phase 1).
"""
from __future__ import annotations

import argparse
import collections
import csv
import re

STAGE_PREFIX = re.compile(r"^/gpfs/projects/ehpc533/users/korbip/data/(v8ml-stages(-8k64k)?/s\d/)?")
DATA_ROOT = "/gpfs/projects/ehpc533/users/korbip/data/"
LANG = re.compile(r"(?:^|/)([a-z]{3}_[A-Z][a-z]{3})(?:-([a-z]{3}_[A-Z][a-z]{3}))?(?:/|$)")


def read_report(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows.append({"category": r["category"], "name": r["name"],
                         "tokens_B": float(r["tokens_B"]),
                         "dir": r["dir"].replace(DATA_ROOT, "").rstrip("/")})
    return rows


def read_blend(path):
    out = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 2:
                continue
            out.append((float(parts[0]), STAGE_PREFIX.sub("", parts[1])))
    return out


def match(rel, report):
    best = None
    for r in report:
        if rel == r["dir"] or rel.startswith(r["dir"] + "/"):
            if best is None or len(r["dir"]) > len(best["dir"]):
                best = r
    if best is None:
        raise SystemExit(f"no report row for shard {rel}")
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--phase1-steps", type=int, default=23691)
    ap.add_argument("--steps", type=int, default=111899, help="last trained step")
    ap.add_argument("--tokens-per-step", type=int, default=2 ** 26)
    ap.add_argument("--large-frac", type=float, default=0.03)
    a = ap.parse_args()

    report = read_report(a.report)
    t1 = min(a.steps, a.phase1_steps) * a.tokens_per_step / 1e9
    t2 = max(0, a.steps - a.phase1_steps) * a.tokens_per_step / 1e9
    w = {1: collections.Counter(), 2: collections.Counter()}
    lang_w = {1: collections.Counter(), 2: collections.Counter()}
    for ph, path in ((1, a.stage1), (2, a.stage2)):
        blend = read_blend(path)
        tot = sum(x for x, _ in blend)
        for x, rel in blend:
            r = match(rel, report)
            w[ph][r["name"], r["category"]] += x / tot
            if r["category"] == "multilingual":
                m = LANG.search(rel)
                key = (m.group(1) + ("-" + m.group(2) if m.group(2) else "")) if m else "unknown"
                lang_w[ph][key] += x / tot

    total_unique = sum(r["tokens_B"] for r in report)
    print(f"Phase 1: {min(a.steps, a.phase1_steps):,} steps = {t1:,.1f}B tokens; "
          f"phase 2: {max(0, a.steps - a.phase1_steps):,} steps = {t2:,.1f}B tokens; "
          f"total {t1 + t2:,.1f}B tokens trained (to step {a.steps:,}).")
    print(f"Unique tokens in the blend (after decontamination): {total_unique:,.1f}B; "
          f"'large' threshold ({a.large_frac:.0%} of all): {a.large_frac * total_unique:,.1f}B.\n")

    print("| category | source | unique B | weight p1 % | weight p2 % | trained B (est.) | epochs | large |")
    print("|---|---|--:|--:|--:|--:|--:|:-:|")
    cat = collections.defaultdict(lambda: [0.0, 0.0])
    rows = []
    for r in report:
        k = (r["name"], r["category"])
        tr = w[1][k] * t1 + w[2][k] * t2
        cat[r["category"]][0] += r["tokens_B"]
        cat[r["category"]][1] += tr
        rows.append((tr, r, k))
    for tr, r, k in sorted(rows, key=lambda x: -x[0]):
        large = "yes" if r["tokens_B"] > a.large_frac * total_unique else ""
        ep = tr / r["tokens_B"] if r["tokens_B"] else float("nan")
        print(f"| {r['category']} | {r['name']} | {r['tokens_B']:,.1f} | {100 * w[1][k]:.2f} | "
              f"{100 * w[2][k]:.2f} | {tr:,.1f} | {ep:.2f} | {large} |")
    tot_tr = sum(v[1] for v in cat.values())
    print("\n| category | unique B | trained B (est.) | share of trained tokens |")
    print("|---|--:|--:|--:|")
    for c, (u, tr) in sorted(cat.items(), key=lambda x: -x[1][1]):
        print(f"| {c} | {u:,.1f} | {tr:,.1f} | {100 * tr / tot_tr:.2f} % |")
    print(f"| **total** | {total_unique:,.1f} | {tot_tr:,.1f} | 100 % |")

    print("\n| language (multilingual part) | trained B (est.) | share of all trained tokens |")
    print("|---|--:|--:|")
    lt = collections.Counter()
    for key in set(lang_w[1]) | set(lang_w[2]):
        lt[key] = lang_w[1][key] * t1 + lang_w[2][key] * t2
    for key, tr in lt.most_common():
        print(f"| {key} | {tr:,.1f} | {100 * tr / tot_tr:.2f} % |")


if __name__ == "__main__":
    main()
