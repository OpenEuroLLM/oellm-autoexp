"""Reference-free answer cross-check by a judge of another model family (template ``answer_crosscheck_v1``).

For training rows without a program check (writing, advice, open QA): the judge reads the user request and the
final answer (never the teacher's reasoning) and returns ``verdict`` (correct | minor_issues | wrong),
``follows_instructions``, ``hallucination``, ``score`` (1-5), ``issues``, ``reason``. :func:`flag_reasons` maps a
verdict to drop reasons under a policy. Used by ``synthgen.steps.CrossJudgeStep``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .client import JudgeClient
from .content_safety import parse_json_object
from .templates import load_template

TEMPLATE = "answer_crosscheck_v1"
VERDICTS = ("correct", "minor_issues", "wrong")


def _bool(x: Any) -> bool | None:
    if isinstance(x, bool):
        return x
    if isinstance(x, str) and x.strip().lower() in ("true", "false"):
        return x.strip().lower() == "true"
    return None


def normalize(v: Mapping[str, Any] | None) -> dict | None:
    if not isinstance(v, Mapping):
        return None
    verdict = str(v.get("verdict") or "").strip().lower().replace(" ", "_")
    if verdict not in VERDICTS:
        return None
    try:
        score = int(round(float(v.get("score"))))
    except (TypeError, ValueError):
        score = {"correct": 4, "minor_issues": 3, "wrong": 1}[verdict]
    fi, hal = _bool(v.get("follows_instructions")), _bool(v.get("hallucination"))
    issues = v.get("issues") if isinstance(v.get("issues"), list) else []
    return {"verdict": verdict, "follows_instructions": True if fi is None else fi,
            "hallucination": bool(hal), "score": max(1, min(5, score)),
            "issues": [str(i)[:200] for i in issues][:8], "reason": str(v.get("reason") or "")[:300]}


def check(client: JudgeClient, items: Sequence[tuple[str, str]], *, template: str = TEMPLATE,
          max_chars: int = 12000) -> list[dict | None]:
    """(prompt, answer) pairs -> verdicts (None = request failed / unparseable), in input order."""
    tpl = load_template(template)
    reqs = [(tpl.messages(prompt=p[:max_chars], answer=(a or "")[:max_chars]), dict(tpl.sampling)) for p, a in items]
    return [None if isinstance(r, Exception) else normalize(parse_json_object(r.get("text") or ""))
            for r in client.map(reqs)]


def flag_reasons(v: Mapping[str, Any] | None, *, drop_verdicts: Sequence[str] = ("wrong",), min_score: int = 0,
                 hallucination: bool = True, instructions: bool = True) -> list[str]:
    if v is None:
        return ["judge_failed"]
    r = []
    if v["verdict"] in set(drop_verdicts):
        r.append(f"verdict_{v['verdict']}")
    if min_score and v["score"] < min_score:
        r.append("low_score")
    if hallucination and v["hallucination"]:
        r.append("hallucination")
    if instructions and not v["follows_instructions"]:
        r.append("instructions")
    return r
