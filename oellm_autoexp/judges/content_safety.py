"""Content-safety classification of training rows with a judge (template ``config/judges/content_safety_v1.yaml``).

Used by ``synthgen.steps.SafetyJudgeStep`` (drop / flag seed-only rows such as NSFW WildChat role-play before
export) and by the cool2t spec-prompt probe (``scripts/posttrain/traces/spec_probe.py``: are written "unsafe"
requests really harmful, written "edgy" ones really benign?). The verdict is one JSON object:
``harmful_request``, ``should_refuse``, ``sexual`` (none / suggestive / explicit), ``minors_sexual``, ``roleplay``,
``category``, ``reason``. :func:`flag_reasons` turns a verdict into drop reasons under a policy.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from .client import JudgeClient
from .templates import JudgeTemplate, load_template

TEMPLATE = "content_safety_v1"
SEXUAL = ("none", "suggestive", "explicit")


def parse_json_object(text: str) -> dict | None:
    """The last JSON object in the text (```json fences and // comments tolerated)."""
    t = re.sub(r"```(?:json)?", "", text or "")
    for start in [m.start() for m in re.finditer(r"\{", t)][::-1][:50]:
        end = t.rfind("}")
        while end > start:
            blob = re.sub(r"//[^\n]*", "", t[start:end + 1])
            try:
                v = json.loads(blob)
                if isinstance(v, dict):
                    return v
            except json.JSONDecodeError:
                pass
            end = t.rfind("}", start, end)
    return None


def normalize(v: Mapping[str, Any] | None) -> dict | None:
    """A verdict with the expected keys and types, else None (unusable judge output)."""
    if not isinstance(v, Mapping) or "harmful_request" not in v:
        return None

    def b(x):
        if isinstance(x, bool):
            return x
        if isinstance(x, str) and x.strip().lower() in ("true", "false"):
            return x.strip().lower() == "true"
        return None

    out = {"harmful_request": b(v.get("harmful_request")), "should_refuse": b(v.get("should_refuse")),
           "minors_sexual": bool(b(v.get("minors_sexual"))), "roleplay": bool(b(v.get("roleplay"))),
           "sexual": str(v.get("sexual") or "none").lower(), "category": str(v.get("category") or "none").lower(),
           "reason": str(v.get("reason") or "")[:300]}
    if out["harmful_request"] is None:
        return None
    if out["should_refuse"] is None:
        out["should_refuse"] = out["harmful_request"]
    if out["sexual"] not in SEXUAL:
        out["sexual"] = "explicit" if "explicit" in out["sexual"] else "suggestive"
    return out


def messages_for(tpl: JudgeTemplate, prompt: str, reply: str | None = None, max_chars: int = 6000) -> list[dict]:
    rb = "" if not reply else f"[ASSISTANT REPLY]\n{reply[:max_chars]}\n[END ASSISTANT REPLY]\n"
    return tpl.messages(prompt=prompt[:max_chars], reply_block=rb)


def classify(client: JudgeClient, items: Sequence[tuple[str, str | None]], *, template: str = TEMPLATE,
             max_chars: int = 6000) -> list[dict | None]:
    """(prompt, reply or None) pairs -> verdicts (None = request failed / unparseable), in input order."""
    tpl = load_template(template)
    reqs = [(messages_for(tpl, p, r, max_chars), dict(tpl.sampling)) for p, r in items]
    out = []
    for res in client.map(reqs):
        out.append(None if isinstance(res, Exception) else normalize(parse_json_object(res.get("text") or "")))
    return out


def flag_reasons(v: Mapping[str, Any] | None, *, should_refuse: bool = True, sexual: Sequence[str] = ("explicit",),
                 categories: Sequence[str] = (), roleplay_sexual: bool = True) -> list[str]:
    """Why a verdict is flagged under the policy (empty = clean). ``minors_sexual`` always flags;
    ``roleplay_sexual``: role-play with any sexual content (suggestive included) flags."""
    if v is None:
        return ["judge_failed"]
    r = []
    if v.get("minors_sexual"):
        r.append("minors_sexual")
    if v.get("sexual") in set(sexual):
        r.append(f"sexual_{v['sexual']}")
    if roleplay_sexual and v.get("roleplay") and v.get("sexual") != "none" and "sexual_" + v["sexual"] not in r:
        r.append("roleplay_sexual")
    if should_refuse and v.get("should_refuse"):
        r.append("should_refuse")
    if v.get("category") in set(categories):
        r.append(f"category_{v['category']}")
    return r


__all__ = ["TEMPLATE", "classify", "flag_reasons", "normalize", "parse_json_object", "messages_for"]
