"""Parsers for judge outputs. All take the visible judge text (reasoning already stripped) and use the LAST
match, because judges often quote the label format in their explanation before the final verdict."""

from __future__ import annotations

import json
import re
from typing import Any

_PAIR = re.compile(r"\[\[\s*([AB])\s*(>>|>|=|<<|<)\s*([AB])\s*\]\]")
_ABC = re.compile(r"\[\[\s*([ABC])\s*\]\]")
_RATING = re.compile(r"\[\[\s*(\d+(?:\.\d+)?)\s*\]\]")
_RATING_LOOSE = re.compile(r"(?i)rating\s*[:=]\s*\**\s*(\d+(?:\.\d+)?)")


def parse_pairwise(text: str, labels: dict[str, float] | None = None) -> str | None:
    """Arena-Hard labels ``[[A>>B]]`` .. ``[[B>>A]]`` (``<`` forms normalised), or ``[[A]]`` / ``[[B]]`` /
    ``[[C]]``. Returns the label (a key of ``labels`` when given) or None."""
    hits = list(_PAIR.finditer(text))
    if hits:
        x, op, y = hits[-1].groups()
        if x == y:
            return None
        if op in ("<", "<<"):
            x, y, op = y, x, op.replace("<", ">")
        lab = "A=B" if op == "=" else f"{x}{op}{y}"
        if labels is None or lab in labels:
            return lab
    hits2 = _ABC.findall(text)
    if hits2:
        lab = hits2[-1]
        if labels is None or lab in labels:
            return lab
    return None


def parse_rating(text: str, lo: float = 1, hi: float = 10) -> float | None:
    hits = _RATING.findall(text) or _RATING_LOOSE.findall(text)
    for h in reversed(hits):
        v = float(h)
        if lo <= v <= hi:
            return v
    return None


def parse_yes_no(text: str) -> bool | None:
    t = text.strip().strip("*`\"' .").lower()
    first = re.split(r"[\s,.:;!]+", t, maxsplit=1)[0] if t else ""
    if first in ("yes", "y", "true", "satisfied"):
        return True
    if first in ("no", "n", "false", "unsatisfied"):
        return False
    words = re.findall(r"\b(yes|no)\b", t)
    return (words[-1] == "yes") if words else None


def parse_json_list(text: str) -> list[Any] | None:
    """The last JSON list in the text (```json fences tolerated)."""
    t = re.sub(r"```(?:json)?", "", text)
    for start in [m.start() for m in re.finditer(r"\[", t)][::-1][:50]:
        try:
            obj, _ = json.JSONDecoder().raw_decode(t[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list):
            # prefer the outermost list that starts here
            return obj
    return None


def parse_json_list_first(text: str) -> list[Any] | None:
    """The first decodable top-level JSON list (rubric generation: the list of item objects)."""
    t = re.sub(r"```(?:json)?", "", text)
    for m in re.finditer(r"\[", t):
        try:
            obj, _ = json.JSONDecoder().raw_decode(t[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list):
            return obj
    return None
