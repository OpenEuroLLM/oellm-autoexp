"""Extractive QA rewards: SQuAD-style EM / token F1, plus abstention for unanswerable items."""

from __future__ import annotations

import collections
import re
import string
from typing import Sequence

ABSTAIN_PATTERNS = [
    r"\bunanswerable\b",
    r"\bcannot be answered\b",
    r"\bcan ?not answer\b",
    r"\bno answer\b",
    r"\bnot (?:mentioned|stated|given|provided|specified|found|answerable)\b",
    r"\bdoes(?: not|n't) (?:say|mention|state|specify|contain|provide)\b",
    r"\b(?:insufficient|not enough) information\b",
    r"\bi (?:do not|don't) know\b",
]
_ABSTAIN_RE = re.compile("|".join(ABSTAIN_PATTERNS), re.IGNORECASE)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: Sequence[str]) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds))


def token_f1(pred: str, golds: Sequence[str]) -> float:
    pt = normalize_answer(pred).split()
    best = 0.0
    for g in golds:
        gt = normalize_answer(g).split()
        if not pt or not gt:
            best = max(best, float(pt == gt))
            continue
        common = collections.Counter(pt) & collections.Counter(gt)
        same = sum(common.values())
        if same == 0:
            continue
        precision, recall = same / len(pt), same / len(gt)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def is_abstention(pred: str) -> bool:
    return bool(_ABSTAIN_RE.search(pred)) and len(pred.split()) <= 40


def extract_short_answer(text: str) -> str:
    """<answer>..</answer> if present, else the 'Answer:' line, else the last line."""
    tags = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if tags:
        return tags[-1].strip()
    m = list(re.finditer(r"^\s*(?:final answer|answer)\s*:\s*(.+)$", text,
                         re.IGNORECASE | re.MULTILINE))
    if m:
        return m[-1].group(1).strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def qa_reward(pred_text: str, golds: Sequence[str] | None, *, metric: str = "f1",
              abstain_correct: float = 1.0, false_abstain: float = 0.0,
              hallucination: float = 0.0, extract: bool = True) -> float:
    """``golds`` empty/None = unanswerable. Answerable: F1 (or EM); abstaining gets
    ``false_abstain``. Unanswerable: ``abstain_correct`` if the model abstains, else
    ``hallucination``."""
    pred = extract_short_answer(pred_text) if extract else pred_text.strip()
    golds = [g for g in (golds or []) if g and g.strip()]
    if not golds:
        return abstain_correct if is_abstention(pred) else hallucination
    if is_abstention(pred):
        return false_abstain
    return exact_match(pred, golds) if metric == "em" else token_f1(pred, golds)
