"""Verifiable instruction-following constraints (IFEval-style checkers, our implementation).

A task lists constraints as dicts ``{"type": <name>, **kwargs}``; :func:`if_reward` returns
1/0 (``mode="all"``, strict) or the satisfied fraction (``mode="mean"``). Checkers see only
the visible answer (after ``</think>``). These are checkers, not the IFEval eval prompts:
RL prompts come from Tulu-3-RLVR-IF-like sets, decontaminated against IFEval/IFBench.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Mapping, Sequence

Checker = Callable[..., bool]
CHECKERS: dict[str, Checker] = {}


def checker(name: str):
    def deco(fn):
        CHECKERS[name] = fn
        return fn

    return deco


def _in_range(n: int, lo: int | None = None, hi: int | None = None) -> bool:
    return (lo is None or n >= lo) and (hi is None or n <= hi)


def _words(text: str) -> list[str]:
    return re.findall(r"\b[\w'-]+\b", text)


@checker("num_words")
def num_words(text, min=None, max=None):
    return _in_range(len(_words(text)), min, max)


@checker("num_sentences")
def num_sentences(text, min=None, max=None):
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if re.search(r"\w", s)]
    return _in_range(len(sents), min, max)


@checker("num_paragraphs")
def num_paragraphs(text, n, separator="***"):
    if separator == "blank":
        parts = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    else:
        parts = [p for p in text.split(separator)]
        if any(not p.strip() for p in parts):
            return False
    return len(parts) == n


@checker("keywords_include")
def keywords_include(text, keywords, min_count=1):
    low = text.lower()
    return all(len(re.findall(rf"\b{re.escape(k.lower())}\b", low)) >= min_count for k in keywords)


@checker("keywords_exclude")
def keywords_exclude(text, keywords):
    low = text.lower()
    return not any(re.search(rf"\b{re.escape(k.lower())}\b", low) for k in keywords)


@checker("keyword_frequency")
def keyword_frequency(text, keyword, min=None, max=None):
    return _in_range(len(re.findall(rf"\b{re.escape(keyword.lower())}\b", text.lower())), min, max)


@checker("letter_frequency")
def letter_frequency(text, letter, min=None, max=None):
    return _in_range(text.lower().count(letter.lower()), min, max)


@checker("all_lowercase")
def all_lowercase(text):
    return text == text.lower() and any(c.isalpha() for c in text)


@checker("all_uppercase")
def all_uppercase(text):
    return text == text.upper() and any(c.isalpha() for c in text)


@checker("capital_words")
def capital_words(text, min=None, max=None):
    return _in_range(sum(1 for w in _words(text) if len(w) > 1 and w.isupper()), min, max)


@checker("json_format")
def json_format(text):
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        json.loads(s)
        return True
    except ValueError:
        return False


@checker("title")
def title(text):
    return re.search(r"<<[^\n<>]+>>", text) is not None


@checker("num_bullets")
def num_bullets(text, n):
    return len(re.findall(r"^\s*[*-]\s+\S", text, re.MULTILINE)) == n


@checker("num_highlights")
def num_highlights(text, min=1):
    return len(re.findall(r"\*[^\n*]+\*", text)) >= min


@checker("end_phrase")
def end_phrase(text, phrase):
    return text.strip().endswith(phrase.strip())


@checker("start_phrase")
def start_phrase(text, phrase):
    return text.strip().startswith(phrase.strip())


@checker("no_commas")
def no_commas(text):
    return "," not in text


@checker("num_placeholders")
def num_placeholders(text, min=1):
    return len(re.findall(r"\[[^\[\]\n]+\]", text)) >= min


@checker("postscript")
def postscript(text, marker="P.S."):
    return re.search(rf"^\s*{re.escape(marker)}", text, re.MULTILINE | re.IGNORECASE) is not None


@checker("quotation")
def quotation(text):
    s = text.strip()
    return len(s) >= 2 and s[0] == '"' and s[-1] == '"'


@checker("num_sections")
def num_sections(text, n, splitter="SECTION"):
    return len(re.findall(rf"^\s*{re.escape(splitter)}\s+\d+", text, re.MULTILINE)) == n


@checker("repeat_prompt")
def repeat_prompt(text, prompt):
    return text.strip().lower().startswith(prompt.strip().lower())


@checker("two_responses")
def two_responses(text, separator="******"):
    parts = [p.strip() for p in text.split(separator)]
    return len(parts) == 2 and all(parts) and parts[0] != parts[1]


@checker("max_chars")
def max_chars(text, n):
    return len(text) <= n


def check_constraints(text: str, constraints: Sequence[Mapping[str, Any]]) -> list[bool]:
    out = []
    for c in constraints:
        c = dict(c)
        kind = c.pop("type")
        fn = CHECKERS.get(kind)
        if fn is None:
            raise ValueError(f"unknown constraint type {kind!r}; known: {sorted(CHECKERS)}")
        try:
            out.append(bool(fn(text, **c)))
        except (TypeError, re.error) as exc:
            raise ValueError(f"bad constraint {kind}: {exc}") from exc
    return out


def if_reward(text: str, constraints: Sequence[Mapping[str, Any]], mode: str = "all") -> float:
    results = check_constraints(text, constraints)
    if not results:
        return 0.0
    if mode == "mean":
        return sum(results) / len(results)
    return float(all(results))
