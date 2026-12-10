"""Per-problem trace selection.

Rule (plan, accepted 2026-12-10):
1. candidates = samples that are verified correct (verifiable items) or acceptable (finished,
   closed reasoning, non-empty answer: chat items), that convert cleanly (convert.py: no
   leaked identity, valid tool calls) and fit the length cap (``max_tokens`` of the rendered
   conversation; SFT packs to 64k, the RL context is 16k -> default 32k);
2. key = the student's mean per-token NLL on the assistant part (nll.py; lowest = most
   learnable), ties within ``nll_tie`` broken by the shorter trace (fewer loss tokens);
3. keep 1 trace per item; for hard / unsolved items up to ``hard_keep`` (2) whose reasoning is
   diverse (character-shingle Jaccard to every kept one < ``max_similarity``, or another
   teacher);
4. without NLL scores (no student server yet) the key is the loss-token count (shortest first).

Each kept trace gets ``selection`` = {rank, key, n_candidates, n_samples, reason}.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

from .schema import normalize_text


def _shingles(text: str, k: int = 8) -> set[str]:
    t = normalize_text(text)
    return {t[i:i + k] for i in range(0, max(1, len(t) - k + 1), 3)}


def jaccard(a: str, b: str) -> float:
    sa, sb = _shingles(a), _shingles(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _good(rec: Mapping) -> bool:
    v = rec.get("verify") or {}
    if v.get("correct") is not None:
        return bool(v["correct"])
    return bool(v.get("acceptable"))


def _trace_text(rec: Mapping) -> str:
    if rec.get("conversation"):
        return "\n".join(m.get("content") or "" for m in rec["conversation"] if m.get("role") == "assistant")
    return (rec.get("reasoning") or "") + "\n" + (rec.get("content") or "")


def select(records: Sequence[Mapping], hard_keep: int = 2, max_tokens: int = 32768, nll_tie: float = 0.01,
           max_similarity: float = 0.7, labels_hard: Sequence[str] = ("hard", "unsolved")) -> tuple[list[dict], dict]:
    """records: generation records with optional ``student_nll`` {mean, tokens, total_tokens} and
    ``convert_ok`` (False: rejected by convert.py). Returns (selected, stats)."""
    by_item: dict[str, list[Mapping]] = defaultdict(list)
    for r in records:
        by_item[r["item_id"]].append(r)
    selected, stats = [], defaultdict(int)
    for iid, recs in by_item.items():
        stats["items"] += 1
        cands = []
        for r in recs:
            if not _good(r):
                stats["rejected_unverified"] += 1
                continue
            if r.get("convert_ok") is False:
                stats["rejected_convert"] += 1
                continue
            nll = r.get("student_nll") or {}
            total = nll.get("total_tokens")
            if total is not None and total > max_tokens:
                stats["rejected_length"] += 1
                continue
            cands.append(r)
        if not cands:
            stats["items_without_trace"] += 1
            continue

        def key(r):
            nll = r.get("student_nll") or {}
            n_tok = nll.get("tokens") or len(_trace_text(r)) / 3.5
            mean = nll.get("mean")
            return (round(mean / nll_tie) if mean is not None else 0, n_tok)
        cands.sort(key=key)
        label = ((recs[0].get("difficulty") or {}).get("label")) or "none"
        keep_n = hard_keep if label in labels_hard else 1
        kept: list[Mapping] = []
        for r in cands:
            if len(kept) >= keep_n:
                break
            if kept:
                other_teacher = all(r["teacher"] != k["teacher"] for k in kept)
                sim = max(jaccard(_trace_text(r), _trace_text(k)) for k in kept)
                if sim >= max_similarity and not other_teacher:
                    stats["skipped_similar"] += 1
                    continue
            kept.append(r)
        for rank, r in enumerate(kept):
            nll = r.get("student_nll") or {}
            out = dict(r)
            out["selection"] = {"rank": rank, "nll_mean": nll.get("mean"), "loss_tokens": nll.get("tokens"),
                                "n_candidates": len(cands), "n_samples": len(recs),
                                "reason": "min_nll" if nll.get("mean") is not None else "shortest",
                                "label": label}
            selected.append(out)
            stats["selected"] += 1
            stats[f"selected_{label}"] += 1
            stats[f"teacher_{r['teacher']}"] += 1
    return selected, dict(stats)
