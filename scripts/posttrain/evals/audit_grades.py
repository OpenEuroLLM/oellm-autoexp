#!/usr/bin/env python
"""Grader audit: list the failed samples of a graded chat-eval task with the evidence needed to tell a model
error from a grader error, and flag suspicious failures.

    python scripts/posttrain/evals/audit_grades.py RUN_DIR TASK --data-dir DATA [--show 20] [--json out.json]

Flags (counts printed, examples shown):
- math (aime*, math500): ``no_pred`` (no \\boxed / final answer extracted), ``alt_match`` (a different extraction
  -- any \\boxed in the answer, the last number, the last $...$ -- equals the gold: possible false negative),
  ``unclosed`` / ``truncated``;
- gpqa_diamond: ``no_pred`` (no letter extracted although the thinking closed), ``alt_match`` (the gold option's
  text or letter appears in the last line);
- ifeval: loose-but-not-strict prompts, per instruction id failure counts;
- code: error kinds (no code block, runtime error, wrong answer, time limit, sandbox / grade errors).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

from chatevals import graders as G  # noqa: E402
from chatevals.parsers import split_reasoning  # noqa: E402
from chatevals.tasks import get_task  # noqa: E402

from oellm_autoexp.rl.rewards import math_verifier as mv  # noqa: E402


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.strip()]


def _alt_math(answer: str) -> list[str]:
    alts = [m for m in re.findall(r"\\boxed\{([^{}]*)\}", answer)]
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", answer[-400:])
    if nums:
        alts.append(nums[-1])
    dollars = re.findall(r"\$([^$]{1,60})\$", answer[-600:])
    if dollars:
        alts.append(dollars[-1])
    return alts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("task")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--show", type=int, default=15)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    task = get_task(args.task)
    recs = {r["id"]: r for r in task.load(args.data_dir)}
    tdir = Path(args.run_dir) / args.task
    samples = {r["id"]: r for r in _jsonl(tdir / "samples.jsonl")}
    graded = _jsonl(tdir / "graded.jsonl")
    flags: Counter = Counter()
    examples: dict[str, list] = {}
    inst_fail: Counter = Counter()

    def flag(kind, item):
        flags[kind] += 1
        examples.setdefault(kind, [])
        if len(examples[kind]) < args.show:
            examples[kind].append(item)

    for it in graded:
        rec = recs[it["id"]]
        for si, g in enumerate(it["grades"]):
            if g.get("correct") in (True, 1, 1.0):
                continue
            s = samples[it["id"]]["samples"][si]
            p = split_reasoning(s["text"], s.get("finish_reason"), thinking=True)
            base = {"id": it["id"], "si": si, "tail": p.answer[-300:], "pred": g.get("pred")}
            if g.get("grade_error"):
                flag("grade_error", {**base, "err": g["grade_error"]})
            if not p.think_closed:
                flags["unclosed"] += 1
                continue
            if s.get("finish_reason") == "length":
                flags["truncated"] += 1
            if task.name in ("aime24", "aime25", "math500"):
                gold = str(rec["answer"])
                if g.get("pred") is None:
                    flag("no_pred", {**base, "gold": gold})
                hits = [a for a in _alt_math(p.answer) if mv.answers_equivalent(a, gold)]
                if hits:
                    flag("alt_match", {**base, "gold": gold, "alt": hits[0]})
                elif g.get("pred") is not None:
                    flags["wrong_value"] += 1
            elif task.name == "gpqa_diamond":
                gold = rec["answer_letter"]
                if g.get("pred") is None:
                    flag("no_pred", {**base, "gold": gold})
                last = p.answer.strip().splitlines()[-1] if p.answer.strip() else ""
                opt = rec["choices"]["ABCD".index(gold)]
                if g.get("pred") != gold and (re.search(rf"\b{gold}\b", last) or opt.strip()[:40] in last):
                    flag("alt_match", {**base, "gold": gold, "last": last[-200:]})
            elif task.name == "ifeval":
                if g.get("prompt_level_loose_acc") and not g.get("prompt_level_strict_acc"):
                    flags["loose_only"] += 1
                for iid, ok in zip(rec["instruction_id_list"], g.get("inst_level_strict_acc") or []):
                    if not ok:
                        inst_fail[iid] += 1
            elif task.is_async:
                kind = str(g.get("error") or g.get("grade_error") or "unknown")
                flag("code:" + kind.split(":")[0][:40], {**base, "stderr": str(g.get("stderr", ""))[-200:]})
    out = {"task": task.name, "flags": dict(flags), "examples": examples,
           "ifeval_instruction_failures": dict(inst_fail.most_common(25))}
    print(json.dumps({"task": task.name, "flags": dict(flags)}, indent=1))
    for kind, exs in examples.items():
        print(f"\n### {kind} ({flags[kind]})")
        for e in exs[: args.show]:
            print(json.dumps(e, ensure_ascii=False)[:700])
    if inst_fail:
        print("\nIFEval strict failures by instruction:", dict(inst_fail.most_common(15)))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
