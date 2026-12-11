"""Rubric generation (offline, teacher) and rubric judging (judges.md §5.1, "Rubrics as Rewards").

A rubric is a list of items {"item": str, "weight": float, "kind": "must" | "must_not" | "nice"}. Every item is
phrased so that "yes" is good. The score is sum(weight * yes) / sum(weight) in [0, 1]; an unparsable item verdict
counts as "no" (and is reported), so a judge failure can never raise a reward.
"""

from __future__ import annotations

import asyncio
from typing import Any, Mapping, Sequence

from .client import JudgeClient
from .parse import parse_json_list, parse_json_list_first, parse_yes_no
from .templates import JudgeTemplate

KINDS = ("must", "must_not", "nice")


def normalize_rubric(items: Any, min_items: int = 1, max_items: int = 12) -> list[dict[str, Any]]:
    """Validate a rubric (from a teacher or a file): strings or {item, weight, kind}; weight in [0.1, 10]."""
    if not isinstance(items, list):
        raise ValueError("rubric must be a list")
    out = []
    for it in items:
        if isinstance(it, str):
            it = {"item": it}
        if not isinstance(it, Mapping) or not str(it.get("item", "")).strip():
            continue
        try:
            w = float(it.get("weight", 1.0))
        except (TypeError, ValueError):
            w = 1.0
        kind = it.get("kind", "must")
        out.append({"item": " ".join(str(it["item"]).split()), "weight": min(10.0, max(0.1, w)),
                    "kind": kind if kind in KINDS else "must"})
    if len(out) < min_items:
        raise ValueError(f"rubric has {len(out)} usable items (< {min_items})")
    return out[:max_items]


def _ref_block(reference: str | None) -> str:
    return f"\n[Reference Answer]\n{reference}\n[End of Reference Answer]\n" if reference else ""


def generate_rubric(client: JudgeClient, tpl: JudgeTemplate, prompt: str, reference: str | None = None,
                    min_items: int = 5, max_items: int = 12) -> list[dict[str, Any]]:
    out = client.judge(tpl.messages(prompt=prompt, reference_block=_ref_block(reference)), tpl.sampling)
    items = parse_json_list_first(out["text"])
    if items is None:
        raise ValueError(f"rubric generation: no JSON list in {out['text'][:200]!r}")
    return normalize_rubric(items, min_items=min_items, max_items=max_items)


def rubric_score(rubric: Sequence[Mapping[str, Any]], verdicts: Sequence[bool | None]) -> float:
    tot = sum(float(it["weight"]) for it in rubric)
    got = sum(float(it["weight"]) for it, v in zip(rubric, verdicts) if v)
    return got / tot if tot else 0.0


def item_requests(tpl: JudgeTemplate, prompt: str, answer: str, rubric: Sequence[Mapping[str, Any]]):
    if tpl.kind == "rubric_batch":
        items = "\n".join(f"{i + 1}. {it['item']}" for i, it in enumerate(rubric))
        return [(tpl.messages(prompt=prompt, answer=answer, items=items), tpl.sampling)]
    return [(tpl.messages(prompt=prompt, answer=answer, item=it["item"]), tpl.sampling) for it in rubric]


def parse_item_outputs(tpl: JudgeTemplate, texts: Sequence[str | None], n: int) -> list[bool | None]:
    if tpl.kind == "rubric_batch":
        lst = parse_json_list(texts[0] or "") if texts else None
        if not isinstance(lst, list) or len(lst) != n:
            return [None] * n
        return [parse_yes_no(str(x)) if not isinstance(x, bool) else x for x in lst]
    return [parse_yes_no(t) if t is not None else None for t in texts]


def judge_rubric(client: JudgeClient, tpl: JudgeTemplate, prompt: str, answer: str,
                 rubric: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    outs = client.map(item_requests(tpl, prompt, answer, rubric))
    texts = [o["text"] if isinstance(o, dict) else None for o in outs]
    verdicts = parse_item_outputs(tpl, texts, len(rubric))
    return {"score": rubric_score(rubric, verdicts), "verdicts": verdicts,
            "unparsed": sum(v is None for v in verdicts), "template": tpl.version}


async def ajudge_rubric(client: JudgeClient, tpl: JudgeTemplate, prompt: str, answer: str,
                        rubric: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    reqs = item_requests(tpl, prompt, answer, rubric)
    outs = await asyncio.gather(*(client.ajudge(m, s) for m, s in reqs), return_exceptions=True)
    texts = [o["text"] if isinstance(o, dict) else None for o in outs]
    verdicts = parse_item_outputs(tpl, texts, len(rubric))
    errors = [repr(o)[:200] for o in outs if isinstance(o, BaseException)]
    return {"score": rubric_score(rubric, verdicts), "verdicts": verdicts,
            "unparsed": sum(v is None for v in verdicts), "errors": errors, "requests": len(reqs),
            "template": tpl.version}
