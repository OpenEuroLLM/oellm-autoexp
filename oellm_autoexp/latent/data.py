"""GSM8K-Aug / GSM8K / GSM-Hard loading, answer parsing and tokenization into reusable pieces.

Every method builds its sequences from the same token pieces, so tokenization never differs between methods:

  question = [bos] + tok(question + "\\n")
  step_i   = tok(step_i + "\\n")              e.g. "<<600*30/100=180>>\\n" (GSM8K-Aug math-expression steps)
  prefix   = tok("The final answer is \\\\boxed{")
  answer   = tok(answer + "}") + [eos]

The answer prefix is forced at inference for every method that does not generate a chain (no-CoT, RiM,
Coconut), and the answer is read until the closing brace.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

ANSWER_PREFIX = "The final answer is \\boxed{"
_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?|-?\.\d+")


@dataclass
class Problem:
    question: str
    answer: str  # canonical string (GSM-Hard floats are formatted without a trailing .0)
    steps: list[str] = field(default_factory=list)


def _fmt_number(x: float) -> str:
    if math.isfinite(x) and float(x).is_integer():
        return str(int(x))
    return repr(float(x))


def load_problems(path: str | Path, limit: int | None = None) -> list[Problem]:
    """Load a split: GSM8K-Aug parquet (question/steps/answer) or GSM-Hard jsonl (input/target)."""
    path = Path(path)
    out: list[Problem] = []
    if path.suffix == ".parquet":
        import pandas as pd

        df = pd.read_parquet(path)
        for q, s, a in zip(df["question"], df["steps"], df["answer"]):
            out.append(Problem(str(q).strip(), str(a).strip().replace(",", ""), [str(x).strip() for x in s]))
            if limit and len(out) >= limit:
                break
    elif path.suffix == ".jsonl":
        with path.open() as f:
            for line in f:
                d = json.loads(line)
                if "input" in d:  # GSM-Hard
                    out.append(Problem(d["input"].strip(), _fmt_number(float(d["target"]))))
                else:
                    out.append(Problem(d["question"].strip(), str(d["answer"]).strip(), list(d.get("steps", []))))
                if limit and len(out) >= limit:
                    break
    else:
        raise ValueError(f"unknown split format: {path}")
    return out


def parse_number(text: str) -> float | None:
    """First number in ``text`` (commas stripped); None if there is none."""
    m = _NUM_RE.search(text.replace("$", ""))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def extract_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` (no nesting needed for numeric answers)."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j = text.find("}", i)
    return text[i + 7 :] if j < 0 else text[i + 7 : j]


def answers_match(pred: str | None, gold: str, rel_tol: float = 1e-4) -> bool:
    if pred is None:
        return False
    p, g = parse_number(pred), parse_number(gold)
    if p is None or g is None:
        return pred.strip() == gold.strip()
    return abs(p - g) <= rel_tol * max(1.0, abs(g))


@dataclass
class Pieces:
    q: list[int]
    steps: list[list[int]]
    prefix: list[int]
    answer: list[int]


class PieceTokenizer:
    """Tokenizes problems into :class:`Pieces` with a HF tokenizer (batched, fast)."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.bos = tokenizer.bos_token_id
        self.eos = tokenizer.eos_token_id
        self.prefix = self._ids([ANSWER_PREFIX])[0]
        self.close = self._ids(["}"])[0]

    def _ids(self, texts: list[str]) -> list[list[int]]:
        if not texts:
            return []
        return self.tok(texts, add_special_tokens=False)["input_ids"]

    def __call__(self, problems: list[Problem]) -> list[Pieces]:
        qs = self._ids([p.question + "\n" for p in problems])
        ans = self._ids([p.answer + "}" for p in problems])
        flat = [s + "\n" for p in problems for s in p.steps]
        flat_ids = self._ids(flat)
        out, k = [], 0
        for p, q, a in zip(problems, qs, ans):
            n = len(p.steps)
            out.append(Pieces(([self.bos] if self.bos is not None else []) + q, flat_ids[k : k + n], self.prefix, a + [self.eos]))
            k += n
        return out
