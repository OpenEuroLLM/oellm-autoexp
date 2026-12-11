#!/usr/bin/env python
"""Offline rubric generation for RL chat prompts (judges.md §5.1 / J3), and offline rubric scoring.

    # teacher writes 5-12 checklist items per prompt
    python scripts/posttrain/evals/rubric_gen.py generate --prompts pool.jsonl --out rubrics.jsonl \
        --judge-url http://TEACHER:8000/v1 [--no-think] [--reference-field reference] [--cache c.jsonl]
    # score responses against stored rubrics (the same code path as the rubric_judge RL verifier)
    python scripts/posttrain/evals/rubric_gen.py score --rubrics rubrics.jsonl --responses resp.jsonl \
        --out scores.jsonl --judge-url http://JUDGE:8000/v1 [--template rubric_item|rubric_batch]

pool.jsonl: {id, prompt, [reference]}; rubrics.jsonl: {id, prompt, rubric: [{item, weight, kind}], rubric_version,
rubric_model}; resp.jsonl: {id, response} (several responses per id allowed). Each rubrics.jsonl row turns into an
RL task spec {"type": "rubric_judge", "prompt": ..., "rubric": ...} (oellm_autoexp/judges/reward.py). Generation is
resumable (ids already in --out are skipped).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from oellm_autoexp.judges import JudgeClient, load_template  # noqa: E402
from oellm_autoexp.judges.rubric import generate_rubric, judge_rubric  # noqa: E402


def _jsonl(p) -> list[dict]:
    path = Path(p)
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["generate", "score"])
    ap.add_argument("--prompts")
    ap.add_argument("--rubrics")
    ap.add_argument("--responses")
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--template", default=None)
    ap.add_argument("--reference-field", default="reference")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    client = JudgeClient(args.judge_url, args.judge_model, cache_path=args.cache, concurrency=args.concurrency,
                         chat_template_kwargs={"enable_thinking": False} if args.no_think else None)
    out = Path(args.out)
    if args.cmd == "generate":
        tpl = load_template(args.template or "rubric_generate")
        done = {r["id"] for r in _jsonl(out)}
        todo = [p for p in _jsonl(args.prompts) if p["id"] not in done][: args.limit]

        def one(p):
            try:
                rub = generate_rubric(client, tpl, p["prompt"], p.get(args.reference_field))
                return {"id": p["id"], "prompt": p["prompt"], "rubric": rub, "rubric_version": tpl.version,
                        "rubric_model": client.model}
            except Exception as e:  # noqa: BLE001
                return {"id": p["id"], "error": repr(e)[:300]}

        n_ok = 0
        with out.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.concurrency) as ex:
            for row in ex.map(one, todo):
                if "error" in row:
                    print(f"[rubric_gen] {row['id']}: {row['error']}", file=sys.stderr)
                    continue
                n_ok += 1
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"generated": n_ok, "failed": len(todo) - n_ok, "skipped_done": len(done), **client.stats}))
        return 0
    tpl = load_template(args.template or "rubric_item")
    rubrics = {r["id"]: r for r in _jsonl(args.rubrics)}
    resps = [r for r in _jsonl(args.responses) if r["id"] in rubrics][: args.limit]

    def score(r):
        rb = rubrics[r["id"]]
        res = judge_rubric(client, tpl, rb["prompt"], r["response"], rb["rubric"])
        return {**{k: v for k, v in r.items() if k != "response"}, **res, "judge": client.model}

    with ThreadPoolExecutor(max(1, args.concurrency // 4)) as ex:
        rows = list(ex.map(score, resps))
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    mean = sum(x["score"] for x in rows) / len(rows) if rows else None
    print(json.dumps({"scored": len(rows), "mean_score": mean,
                      "unparsed_items": sum(x["unparsed"] for x in rows), **client.stats}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
