#!/usr/bin/env python
"""Pairwise judging of response pairs (both orders) with a self-hosted judge, optionally scored against gold.

    python scripts/posttrain/evals/judge_pairs.py --pairs pairs.jsonl --out results.jsonl \
        --judge-url http://HOST:PORT/v1 [--judge-model NAME] [--template pairwise_short] \
        [--no-think] [--cache judge_cache.jsonl] [--limit N] [--metaeval report.md]

pairs.jsonl: {id, prompt, a, b, [gold: a|b|tie], [lang], [category]} (the Judge Calibration Bench import
format plus an optional gold label; fetch_judge_benchmarks.py writes such files). Results: one
``PairResult`` row per pair (+ len_a / len_b in words). Rerunning reuses the judge cache.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from oellm_autoexp.judges import JudgeClient, load_template  # noqa: E402
from oellm_autoexp.judges import metaeval as ME  # noqa: E402
from oellm_autoexp.judges.pairwise import judge_pairs  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--template", default="pairwise_short")
    ap.add_argument("--mode", choices=["average", "consistent"], default="average")
    ap.add_argument("--one-order", action="store_true", help="judge only (A=a, B=b)")
    ap.add_argument("--no-think", action="store_true", help="chat_template_kwargs enable_thinking=false")
    ap.add_argument("--max-tokens", type=int, default=None, help="override the template's judge max_tokens")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--metaeval", default=None, help="write an agreement report vs the pairs' gold labels")
    args = ap.parse_args(argv)

    pairs = [json.loads(x) for x in Path(args.pairs).read_text(encoding="utf-8").split("\n") if x.strip()]
    pairs = pairs[: args.limit] if args.limit else pairs
    tpl = load_template(args.template)
    if args.max_tokens:
        from dataclasses import replace
        tpl = replace(tpl, sampling={**tpl.sampling, "max_tokens": args.max_tokens})
    client = JudgeClient(args.judge_url, args.judge_model, cache_path=args.cache, concurrency=args.concurrency,
                         chat_template_kwargs={"enable_thinking": False} if args.no_think else None)
    res = judge_pairs(client, tpl, pairs, both_orders=not args.one_order, mode=args.mode)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for p, r in zip(pairs, res):
            row = {**r.row(), "len_a": len(p["a"].split()), "len_b": len(p["b"].split())}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"judge": client.model, "template": tpl.version, "pairs": len(res), **client.stats}))
    gold = {str(p["id"]): p.get("gold") for p in pairs if p.get("gold")}
    if gold:
        items = {str(p["id"]): p for p in pairs}
        rep = ME.agreement([r.row() for r in res], gold, items, groups=("source", "category", "lang"))
        md = ME.report_markdown(f"{client.model} / {tpl.version} on {Path(args.pairs).name}", rep)
        print(md)
        if args.metaeval:
            Path(args.metaeval).write_text(md)
            Path(args.metaeval).with_suffix(".json").write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
