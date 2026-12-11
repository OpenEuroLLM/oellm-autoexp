#!/usr/bin/env python
"""Public judge benchmarks -> gold-labelled pairs JSONL ({id, prompt, a, b, gold, source, category}).

    python scripts/posttrain/evals/fetch_judge_benchmarks.py --out DIR [--per-subset 20] [--seed 0]

- RewardBench 2 (allenai/reward-bench-2, ODC-BY): one pair per prompt, chosen[0] vs rejected[0], subsets
  Factuality / Precise IF / Math / Safety / Focus (Ties is a rating-only subset, skipped). The official RB2
  score is best-of-4 accuracy with pointwise ratings; this pairwise variant is easier (chance 50 %, not 25 %).
- JudgeBench (ScalerLab/JudgeBench, MIT; GPT-4o response pairs): label "A>B" / "B>A" as gold (pairs with
  "A=B" skipped); categories knowledge / reasoning / math / coding (from ``source``).
a / b are shuffled with the seed, so the gold side is balanced. Needs internet (download on the workstation,
copy the output to the cluster); RB2 needs pandas + pyarrow to read the parquet file.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

HF = "https://huggingface.co/datasets"
RB2_URL = f"{HF}/allenai/reward-bench-2/resolve/main/data/test-00000-of-00001.parquet"
JB_URL = f"{HF}/ScalerLab/JudgeBench/resolve/main/data/gpt-00000-of-00001.jsonl"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def _pair(rng: random.Random, pid: str, prompt: str, good: str, bad: str, **meta) -> dict:
    if rng.random() < 0.5:
        return {"id": pid, "prompt": prompt, "a": good, "b": bad, "gold": "a", **meta}
    return {"id": pid, "prompt": prompt, "a": bad, "b": good, "gold": "b", **meta}


def rewardbench2(per_subset: int, rng: random.Random, path: str | None = None) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(path or io.BytesIO(_get(RB2_URL)))
    by = defaultdict(list)
    for r in df.itertuples():
        if r.subset == "Ties" or len(r.chosen) < 1 or len(r.rejected) < 1:
            continue
        by[r.subset].append(r)
    out = []
    for sub, rows in sorted(by.items()):
        for r in rng.sample(rows, min(per_subset, len(rows))):
            out.append(_pair(rng, f"rb2/{r.id}", r.prompt, str(r.chosen[0]), str(r.rejected[0]),
                             source="rewardbench2", category=sub, lang="en"))
    return out


def judgebench(per_subset: int, rng: random.Random, path: str | None = None) -> list[dict]:
    raw = Path(path).read_bytes() if path else _get(JB_URL)
    by = defaultdict(list)
    for line in raw.decode().split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["label"] not in ("A>B", "B>A"):
            continue
        src = r["source"]
        cat = ("math" if "math" in src else "coding" if "livecodebench" in src else
               "reasoning" if "livebench-reasoning" in src else "knowledge")
        by[cat].append(r)
    out = []
    for cat, rows in sorted(by.items()):
        for r in rng.sample(rows, min(per_subset, len(rows))):
            good, bad = ((r["response_A"], r["response_B"]) if r["label"] == "A>B"
                         else (r["response_B"], r["response_A"]))
            out.append(_pair(rng, f"jb/{r['pair_id']}", r["question"], good, bad, source="judgebench",
                             category=cat, lang="en", origin=r["source"]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-subset", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rb2-file", default=None, help="local RB2 parquet instead of downloading")
    ap.add_argument("--jb-file", default=None, help="local JudgeBench gpt jsonl instead of downloading")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn, src in (("rewardbench2", rewardbench2, args.rb2_file), ("judgebench", judgebench, args.jb_file)):
        rows = fn(args.per_subset, random.Random(args.seed), src)
        p = out / f"{name}_pairs_s{args.seed}_n{args.per_subset}.jsonl"
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{p}: {len(rows)} pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
