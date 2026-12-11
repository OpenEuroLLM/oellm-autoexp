#!/usr/bin/env python3
"""Checker coverage of instruction-following RL sources (docs/nucleus_hybrid_posttraining/datasets.md §IF).

For every row: can our native checkers (oellm_autoexp.traces.sources.map_ifeval) express all its
constraints, and can the official vendored checkers (rl/rewards/ifeval_official)? A row counts as
covered when every constraint maps AND the checker runs on a probe response without raising.
Rows that open-instruct's training screen (``if_training_issues``) rejects are counted separately.

    python scripts/posttrain/data/if_coverage.py --source if_multi=<parquet> --source rlvr=<parquet> ...
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from oellm_autoexp.rl.rewards.instruction import check_constraints, constraints_from_ground_truth  # noqa: E402
from oellm_autoexp.rl.rewards.ifeval_official.ifeval_constraints import if_training_issues  # noqa: E402

PROBE = ("Here is my answer. It has two sentences.\n\n***\n\nA second paragraph, with a list:\n"
         "* one\n* two\nP.S. done")


def rows(path: str):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        yield from pq.read_table(path).to_pylist()
    else:
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def ground_truth(row: dict):
    if "ground_truth" in row and row["ground_truth"] is not None:
        gt = row["ground_truth"]
        # Dolci-RL-Zero-IF wraps the bundle string in a JSON list once more
        if isinstance(gt, str) and gt.startswith('["'):
            gt = json.loads(gt)[0]
        return gt
    ids = row["instruction_id_list"]
    kws = row["kwargs"]
    ids = ast.literal_eval(ids) if isinstance(ids, str) else ids
    kws = ast.literal_eval(kws) if isinstance(kws, str) else kws
    return {"instruction_id": list(ids), "kwargs": list(kws)}


def native_ok(gt) -> bool:
    from oellm_autoexp.traces.sources import map_ifeval
    from oellm_autoexp.rl.rewards.ifeval_official.ifeval_constraints import parse_constraint_bundle
    obj = json.loads(gt) if isinstance(gt, str) and gt.lstrip().startswith("{") else gt
    if isinstance(obj, dict) and "func_name" in obj:
        return False  # RLVR func_name format is not mapped by traces/sources.py
    try:
        b = parse_constraint_bundle(gt)
        return all(map_ifeval(i, k) is not None for i, k in zip(b["instruction_id"], b["kwargs"]))
    except (KeyError, TypeError, ValueError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", required=True, help="name=path")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    report = {}
    for spec in a.source:
        name, path = spec.split("=", 1)
        c = collections.Counter()
        unknown = collections.Counter()
        errors = collections.Counter()
        for n, row in enumerate(rows(path)):
            if a.limit and n >= a.limit:
                break
            c["rows"] += 1
            gt = ground_truth(row)
            c["native"] += native_ok(gt)
            try:
                cons = constraints_from_ground_truth(gt)
            except ValueError as exc:
                unknown[str(exc)[:80]] += 1
                continue
            try:
                check_constraints(PROBE, cons)
            except Exception as exc:  # noqa: BLE001 - counted per type
                errors[f"{type(exc).__name__}: {str(exc)[:60]}"] += 1
                continue
            c["official"] += 1
            if cons[0].get("suite") == "rlvr":  # func_name targets: the screen does not apply
                c["official_admitted"] += 1
                continue
            try:
                if not if_training_issues(gt):
                    c["official_admitted"] += 1
            except (ValueError, TypeError):
                pass
        r = {k: c[k] for k in ("rows", "native", "official", "official_admitted")}
        r.update({f"{k}_frac": round(c[k] / max(c["rows"], 1), 4) for k in ("native", "official", "official_admitted")})
        r["unknown"] = dict(unknown.most_common(10))
        r["errors"] = dict(errors.most_common(10))
        report[name] = r
        print(name, json.dumps(r), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
