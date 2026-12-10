"""Difficulty from our own model's pass@k (and, later, teacher disagreement).

The student's samples come from the generation runner with ``SamplingPolicy.fixed(k)`` and the
student as the only "teacher" (records in ``<work>/student_records/<name>/``), served by vLLM
from the ambitious HF export with our fork (scripts/posttrain/traces/serve_student_mn5.sh).

Labels (pass rate p = correct / n):
    unsolved  p == 0          -> kept, marked hard (teachers get the largest budget)
    hard      0 < p <= hard_max (0.3)
    medium    hard_max < p < keep_below (0.7)
    easy      p >= keep_below -> dropped by default (the student already solves it)
    none      no verifier / no student samples
``pass_at_k`` is the unbiased estimator 1 - C(n-c, k) / C(n, k) (Chen et al. 2021).
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Mapping, Sequence

from .schema import PoolItem


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def aggregate(records: Iterable[Mapping]) -> dict[str, dict]:
    """item_id -> {n, correct, rate, mean_reward, truncated} over the student's records."""
    agg: dict[str, dict] = defaultdict(lambda: {"n": 0, "correct": 0, "reward_sum": 0.0, "truncated": 0})
    for r in records:
        v = r.get("verify") or {}
        if v.get("correct") is None:
            continue
        a = agg[r["item_id"]]
        a["n"] += 1
        a["correct"] += int(bool(v["correct"]))
        a["reward_sum"] += float(v.get("reward") or 0.0)
        a["truncated"] += int(r.get("finish_reason") == "length")
    out = {}
    for iid, a in agg.items():
        out[iid] = {"n": a["n"], "correct": a["correct"], "rate": a["correct"] / a["n"],
                    "mean_reward": a["reward_sum"] / a["n"], "truncated": a["truncated"]}
    return out


def label(rate: float | None, hard_max: float = 0.3, keep_below: float = 0.7) -> str:
    if rate is None:
        return "none"
    if rate == 0:
        return "unsolved"
    if rate <= hard_max:
        return "hard"
    if rate < keep_below:
        return "medium"
    return "easy"


def apply(items: Sequence[PoolItem], student: Mapping[str, dict], hard_max: float = 0.3,
          keep_below: float = 0.7, drop_easy: bool = True, k_report: Sequence[int] = (1, 4),
          model: str | None = None) -> tuple[list[PoolItem], dict]:
    """Write meta.difficulty on every item; return (kept, stats)."""
    kept, counts = [], defaultdict(int)
    for it in items:
        s = student.get(it.id)
        if it.verifier is None or s is None:
            it.meta["difficulty"] = {"label": "none"}
            counts["none"] += 1
            kept.append(it)
            continue
        lab = label(s["rate"], hard_max, keep_below)
        it.meta["difficulty"] = {"label": lab, "student": model, "n": s["n"], "correct": s["correct"],
                                 "rate": round(s["rate"], 4),
                                 **{f"pass@{k}": round(pass_at_k(s["n"], s["correct"], k), 4)
                                    for k in k_report if k <= s["n"]}}
        counts[lab] += 1
        if lab == "easy" and drop_easy:
            continue
        kept.append(it)
    return kept, {"labels": dict(counts), "kept": len(kept), "items": len(items),
                  "hard_max": hard_max, "keep_below": keep_below}


def teacher_disagreement(records: Iterable[Mapping]) -> dict[str, float]:
    """item_id -> fraction of teachers whose majority answer is wrong (needs >= 2 teachers);
    a later difficulty signal for items the student never sampled."""
    per: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        v = r.get("verify") or {}
        if v.get("correct") is None:
            continue
        per[r["item_id"]][r["teacher"]].append(int(bool(v["correct"])))
    out = {}
    for iid, by_t in per.items():
        if len(by_t) < 2:
            continue
        wrong = sum(1 for xs in by_t.values() if sum(xs) * 2 < len(xs))
        out[iid] = wrong / len(by_t)
    return out
