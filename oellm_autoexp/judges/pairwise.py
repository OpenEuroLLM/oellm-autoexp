"""Pairwise (both orders) and pointwise judging.

Order handling: every pair is judged as (A=a, B=b) and as (A=b, B=a). The second verdict is mapped back to the
canonical orientation, then
- ``score_a``: mean of the two per-order scores for ``a`` (template ``labels``: A>>B 1, A>B .75, tie .5 ...);
- ``consistent``: both orders prefer the same side (or both tie);
- ``final``: "a" / "b" / "tie" by the averaged score (|score_a - .5| < ``tie_margin`` -> tie); with
  ``mode="consistent"`` an inconsistent pair is a tie (Arena-Hard / MT-Bench practice);
- ``battle``: Arena-Hard battle labels of each order from a's point of view ("W>>", "W>", "T", "L>", "L>>").
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Sequence

from .client import JudgeClient
from .parse import parse_pairwise, parse_rating
from .templates import JudgeTemplate

_SWAP = str.maketrans({"A": "B", "B": "A"})


def swap_label(label: str | None) -> str | None:
    """A verdict seen with swapped answers, in the canonical orientation ("A>B" -> "B>A", "A" -> "B")."""
    if label is None:
        return None
    if label in ("C", "A=B", "B=A"):
        return label
    return label.translate(_SWAP)


def battle_label(label: str | None) -> str | None:
    """Canonical-orientation verdict -> battle label from a's point of view."""
    if label is None:
        return None
    if label in ("C", "A=B", "B=A"):
        return "T"
    strong = ">>" in label
    if label.startswith("A"):
        return "W>>" if strong else "W>"
    return "L>>" if strong else "L>"


def _side(score: float | None, margin: float = 1e-9) -> str | None:
    if score is None:
        return None
    if score > 0.5 + margin:
        return "a"
    if score < 0.5 - margin:
        return "b"
    return "tie"


@dataclasses.dataclass
class PairResult:
    id: str
    verdict_ab: str | None  # judged with A=a, B=b
    verdict_ba: str | None  # judged with A=b, B=a, mapped back to the canonical orientation
    score_ab: float | None
    score_ba: float | None
    score_a: float | None
    consistent: bool | None
    final: str | None  # a | b | tie | None (unparsable)
    battles: list[str | None]
    template: str
    judge: str | None
    raw: list[str]

    def row(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def pair_requests(tpl: JudgeTemplate, prompt: str, a: str, b: str, both_orders: bool = True
                  ) -> list[tuple[list[dict], Mapping[str, Any]]]:
    reqs = [(tpl.messages(prompt=prompt, answer_a=a, answer_b=b), tpl.sampling)]
    if both_orders:
        reqs.append((tpl.messages(prompt=prompt, answer_a=b, answer_b=a), tpl.sampling))
    return reqs


def combine(pid: str, tpl: JudgeTemplate, texts: Sequence[str | None], judge: str | None = None,
            mode: str = "average", tie_margin: float = 0.0) -> PairResult:
    labels = dict(tpl.labels or {"A": 1.0, "B": 0.0, "C": 0.5})
    v_ab = parse_pairwise(texts[0], labels) if texts and texts[0] is not None else None
    v_ba_raw = parse_pairwise(texts[1], labels) if len(texts) > 1 and texts[1] is not None else None
    v_ba = swap_label(v_ba_raw)
    s_ab = labels.get(v_ab) if v_ab else None
    s_ba = labels.get(v_ba) if v_ba else None
    scores = [s for s in (s_ab, s_ba) if s is not None]
    score_a = sum(scores) / len(scores) if scores else None
    consistent = None
    if s_ab is not None and s_ba is not None:
        consistent = _side(s_ab) == _side(s_ba)
    final = _side(score_a, max(tie_margin, 1e-9))
    if mode == "consistent" and consistent is False:
        final = "tie"
    return PairResult(id=pid, verdict_ab=v_ab, verdict_ba=v_ba, score_ab=s_ab, score_ba=s_ba,
                      score_a=score_a, consistent=consistent, final=final,
                      battles=[battle_label(v_ab), battle_label(v_ba)], template=tpl.version,
                      judge=judge, raw=[t or "" for t in texts])


def judge_pairs(client: JudgeClient, tpl: JudgeTemplate, pairs: Sequence[Mapping[str, Any]], *,
                both_orders: bool = True, mode: str = "average") -> list[PairResult]:
    """``pairs``: {id, prompt, a, b}. All judge calls go through ``client.map`` (threads, cache)."""
    reqs, spans = [], []
    for p in pairs:
        r = pair_requests(tpl, p["prompt"], p["a"], p["b"], both_orders)
        spans.append((len(reqs), len(r)))
        reqs.extend(r)
    outs = client.map(reqs)
    res = []
    for p, (i, n) in zip(pairs, spans):
        texts = [o["text"] if isinstance(o, dict) else None for o in outs[i:i + n]]
        res.append(combine(str(p["id"]), tpl, texts, client.model, mode))
    return res


async def ajudge_pair(client: JudgeClient, tpl: JudgeTemplate, pid: str, prompt: str, a: str, b: str,
                      mode: str = "average") -> PairResult:
    import asyncio

    outs = await asyncio.gather(*(client.ajudge(m, s) for m, s in pair_requests(tpl, prompt, a, b)))
    return combine(pid, tpl, [o["text"] for o in outs], client.model, mode)


def judge_pointwise(client: JudgeClient, tpl: JudgeTemplate, items: Sequence[Mapping[str, Any]]
                    ) -> list[dict[str, Any]]:
    """``items``: {id, prompt, answer, [reference]} -> {id, rating (1-10 or None), raw}."""
    reqs = []
    for it in items:
        ref = it.get("reference")
        block = (f"\n[Reference Answer]\n{ref}\n[End of Reference Answer]\n" if ref else "")
        reqs.append((tpl.messages(prompt=it["prompt"], answer=it["answer"], reference_block=block),
                     tpl.sampling))
    outs = client.map(reqs)
    return [{"id": it["id"], "rating": parse_rating(o["text"]) if isinstance(o, dict) else None,
             "raw": o["text"] if isinstance(o, dict) else repr(o), "template": tpl.version}
            for it, o in zip(items, outs)]
