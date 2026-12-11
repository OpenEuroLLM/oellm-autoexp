"""Final-answer verifiers of the generated tool environments (``rl/envs``), registered in
``rl.rewards.VERIFIERS``. Programmatic, no LLM judge. The answer is read from the last
``<answer>...</answer>`` (else an ``Answer:`` line, else the last line), see
:func:`~oellm_autoexp.rl.rewards.qa.extract_short_answer`.

``short_answer`` -- text answers with aliases::

    {"type": "short_answer", "answers": ["United States", "USA", ...],
     "match": "exact" | "contains",       # contains: gold tokens appear contiguously in the
     "max_extra_tokens": 3,                # prediction, which has at most this many extra tokens
     "kind": "text" | "set"}               # set: comma/semicolon/newline separated items,
                                           # compared as a set (order-free) against answers[0]

Normalization: Unicode accents folded, case folded, punctuation removed (``-`` and ``/``
become spaces), articles (a/an/the) dropped, whitespace collapsed; numbers written with
thousands separators are joined ("1,234" == "1234").

``numeric`` -- one number with a tolerance::

    {"type": "numeric", "value": 1234.5, "abs_tol": 0.01, "rel_tol": 0.0}

The extracted answer must contain exactly one number (currency signs, units, ``%`` and
thousands separators are ignored); several numbers score 0, so listing candidates never pays.
"""

from __future__ import annotations

import math
import re
import string
import unicodedata
from typing import Any, Mapping, Sequence

from .qa import extract_short_answer

_PUNCT = set(string.punctuation) - {"-", "/"}
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
_NUMBER = re.compile(r"[-+−]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def normalize(s: str) -> str:
    s = _THOUSANDS.sub("", fold(s).casefold())
    s = s.replace("-", " ").replace("/", " ").replace("–", " ")
    s = "".join(" " if ch in _PUNCT else ch for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _contains(pred: list[str], gold: list[str], max_extra: int) -> bool:
    if not gold or len(pred) - len(gold) > max_extra:
        return False
    n = len(gold)
    return any(pred[i:i + n] == gold for i in range(len(pred) - n + 1))


def text_match(pred: str, golds: Sequence[str], match: str = "exact",
               max_extra_tokens: int = 3) -> bool:
    p = normalize(pred)
    for g in golds:
        g = normalize(str(g))
        if not g:
            continue
        if p == g:
            return True
        if match == "contains" and _contains(p.split(), g.split(), max_extra_tokens):
            return True
    return False


def split_items(s: str) -> list[str]:
    parts = re.split(r"[,;\n]", s)
    return [normalize(p) for p in parts if normalize(p)]


def short_answer_reward(visible: str, spec: Mapping[str, Any]) -> tuple[float, dict]:
    pred = extract_short_answer(visible)
    golds = spec.get("answers") or []
    if not golds:
        raise ValueError(f"short_answer verifier needs answers: {dict(spec)}")
    if spec.get("kind", "text") == "set":
        got = set(split_items(pred))
        want = set(split_items(str(golds[0])))
        ok = got == want
        info = {"pred": pred[:200]}
        if not ok:
            info["feedback"] = (f"The answer lists {len(got)} items; the set of items is not "
                                "correct.")
        return float(ok), info
    ok = text_match(pred, golds, spec.get("match", "exact"), int(spec.get("max_extra_tokens", 3)))
    info = {"pred": pred[:200]}
    if not ok:
        info["feedback"] = "The final answer is wrong." if pred else \
            "No final answer was given in <answer></answer> tags."
    return float(ok), info


def parse_numbers(s: str) -> list[float]:
    s = _THOUSANDS.sub("", fold(s)).replace("−", "-")
    s = re.sub(r"(?<=\d) (?=\d{3}\b)", "", s)  # "1 234" (thin-space style groups)
    out = []
    for m in _NUMBER.finditer(s):
        try:
            out.append(float(m.group(0).replace("−", "-")))
        except ValueError:
            pass
    return out


def numeric_reward(visible: str, spec: Mapping[str, Any]) -> tuple[float, dict]:
    pred = extract_short_answer(visible)
    nums = parse_numbers(pred)
    target = float(spec["value"])
    info: dict[str, Any] = {"pred": pred[:200]}
    if len(nums) != 1:
        info["feedback"] = ("No number was given as the final answer." if not nums else
                            "The final answer must be a single number.")
        return 0.0, info
    tol = max(float(spec.get("abs_tol", 1e-6)), float(spec.get("rel_tol", 0.0)) * abs(target))
    ok = math.isfinite(nums[0]) and abs(nums[0] - target) <= tol + 1e-12
    if not ok:
        info["feedback"] = f"The final answer {nums[0]:g} is wrong."
    return float(ok), info


def register(register_verifier) -> None:
    register_verifier("short_answer", short_answer_reward)
    register_verifier("numeric", numeric_reward)
