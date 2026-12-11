#!/usr/bin/env python
"""Agreement of judge results with human labels (Judge Calibration Bench export) or benchmark gold labels.

    # human labels (export format: oellm_autoexp/judges/metaeval.py docstring)
    python scripts/posttrain/evals/judge_metaeval.py --export bench_export.json \
        --results judgeA.jsonl [--results judgeB.jsonl ...] [--min-conf 2] [--out report.md]
    # gold-labelled pairs (fetch_judge_benchmarks.py output)
    python scripts/posttrain/evals/judge_metaeval.py --pairs rb2_pairs.jsonl --results judgeA.jsonl

--export without --results prints the human-side statistics only (inter-annotator kappa, leave-one-out
accuracy, position / length bias of the labellers) and can write the pairs for judging (--write-pairs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from oellm_autoexp.judges import metaeval as ME  # noqa: E402


def _jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").split("\n") if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--export", help="Judge Calibration Bench export JSON")
    src.add_argument("--pairs", help="pairs JSONL with gold labels")
    ap.add_argument("--results", action="append", default=[], help="judge results JSONL (repeatable)")
    ap.add_argument("--min-labels", type=int, default=1)
    ap.add_argument("--min-conf", type=float, default=None)
    ap.add_argument("--write-pairs", default=None, help="(--export) write the labelled items as pairs JSONL")
    ap.add_argument("--out", default=None, help="markdown report (+ .json)")
    args = ap.parse_args(argv)

    human = None
    if args.export:
        items, labels = ME.load_export(args.export)
        human = ME.human_summary(items, labels)
        gold = ME.human_gold(labels, args.min_labels, args.min_conf)
        if args.write_pairs:
            with open(args.write_pairs, "w", encoding="utf-8") as fh:
                for pid in labels:
                    it = items[pid]
                    fh.write(json.dumps({k: it.get(k) for k in ("id", "prompt", "a", "b", "lang", "category")}
                                        | {"gold": gold.get(pid)}, ensure_ascii=False) + "\n")
    else:
        rows = _jsonl(args.pairs)
        items = {str(p["id"]): p for p in rows}
        gold = {k: p.get("gold") for k, p in items.items()}
    md, js = [], {"human": human, "judges": {}}
    if human:
        md.append(f"Humans: {json.dumps(human)}\n")
    for path in args.results:
        res = ME.agreement(_jsonl(path), gold, items, groups=("lang", "category", "source"))
        js["judges"][path] = res
        md.append(ME.report_markdown(Path(path).stem, res, human))
    text = "\n".join(md)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(js, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
