"""Thinking levels: ``/think low|medium|high`` (and ``/no_think``) rows for the same prompt.

Format (chat_template.py ``apply_mode_flag(messages, True, level)``): the system turn's last line is
``/think low``, ``/think medium``, ``/think high`` or ``/no_think``; a bare ``/think`` (and no flag at all) means
medium. The row carries ``meta.thinking_level``; build_chat_mask_data.py renders the flag from it (low / high
always flagged; medium split between "/think medium", "/think" and unflagged).

Data: the teacher's effort parameter alone does not give separated lengths reliably (probe: :func:`probe`), so
levels are made by SELECTION among verified-correct traces of one prompt, drawn from three steered arms:

* low arm: effort "low" (if the server takes it) + a system note asking for brief reasoning;
* medium arm: the default;
* high arm: effort "max" + a note asking for a thorough check (alternative method, edge cases).

The steering notes are NOT in the training row (only the flag is). Among the correct candidates:
medium = the median-length candidate of the medium arm (all correct ones if that arm has none), low = the
shortest correct candidate if its reasoning is <= ``low_ratio`` x medium, high = the longest if >= ``high_ratio``
x medium (lengths in reasoning characters). A prompt is emitted only when low or high separates; levels that do
not separate are left out (counted). No-think: one thinking-off answer, verified, as a ``/no_think`` row.
"""

from __future__ import annotations

import asyncio
import dataclasses
import statistics
from typing import Mapping, Sequence

from oellm_autoexp.rl.rewards.math_verifier import answers_equivalent, extract_answer

from .common import Teacher, Usage, check_assistant, conv_row, gather_limited, message, note_leak_problems, record

LEVELS = ("low", "medium", "high")

STEER = {
    "low": "Reasoning budget: LOW. Think briefly -- only the essential steps, no double-checking, no exploration "
           "of alternatives -- then give the answer.",
    "medium": None,
    "high": "Reasoning budget: HIGH. Think thoroughly: work the problem out carefully, consider alternative "
            "approaches and edge cases, and verify the result by an independent check before you answer.",
}


@dataclasses.dataclass
class LevelArm:
    name: str                   # low / medium / high
    effort: str | None = None   # server reasoning effort, None = default
    steer: bool = True          # add the STEER note
    samples: int = 2


DEFAULT_ARMS = (LevelArm("low", "low", True, 2), LevelArm("medium", None, False, 2),
                LevelArm("high", "max", True, 2))


def is_correct(content: str, verifier: Mapping | None) -> bool | None:
    if not verifier or verifier.get("type") != "math":
        return None
    pred = extract_answer(content or "")
    return bool(pred is not None and answers_equivalent(pred, str(verifier.get("answer"))))


def _messages(prompt: str, steer: str | None) -> list[dict]:
    return ([{"role": "system", "content": steer}] if steer else []) + [{"role": "user", "content": prompt}]


async def probe(teacher: Teacher, items: Sequence[Mapping], efforts: Sequence[str | None] = (None, "low", "medium",
                "high", "max"), samples: int = 2, steer: bool = False, concurrency: int = 8,
                on_row=None) -> list[dict]:
    """Effort / steering probe: one row per (item, arm, sample) with reasoning length, tokens and correctness
    (``on_row(row)`` as each finishes)."""
    async def one(it, eff, s, st):
        row = await _one(it, eff, s, st)
        if on_row:
            on_row(row)
        return row

    async def _one(it, eff, s, st):
        u = Usage()
        note = STEER.get(eff) if st and eff in STEER else None
        rep = await teacher.ask(_messages(it["prompt"], note), think=True, key=(it["id"], "probe", eff, st, s),
                                effort=eff if eff not in (None, "default") else None, usage=u)
        return {"id": it["id"], "effort": eff or "default", "steer": bool(note), "sample": s,
                "reasoning_chars": len(rep.reasoning), "content_chars": len(rep.content),
                "completion_tokens": (rep.usage or {}).get("completion_tokens"),
                "finish_reason": rep.finish_reason, "error": rep.error,
                "correct": is_correct(rep.content, it.get("verifier"))}

    jobs = [one(it, e, s, st) for it in items for e in efforts for s in range(samples)
            for st in ((False, True) if steer and e in ("low", "high") else (False,))]
    return await gather_limited(jobs, concurrency)


def summarize_probe(rows: Sequence[Mapping]) -> dict:
    """Per arm: n, accuracy, median / mean reasoning chars and completion tokens, cap hits; plus the per-item
    length ratio of each arm to the default arm (median over items)."""
    arms: dict[str, list] = {}
    for r in rows:
        arms.setdefault(f"{r['effort']}{'+steer' if r.get('steer') else ''}", []).append(r)
    out = {}
    base = {}
    for r in arms.get("default", []):
        base.setdefault(r["id"], []).append(r["reasoning_chars"])
    for k, rs in sorted(arms.items()):
        ok = [r for r in rs if not r.get("error")]
        toks = sorted(r["completion_tokens"] or 0 for r in ok)
        rc = sorted(r["reasoning_chars"] for r in ok)
        ratios = []
        per_item: dict = {}
        for r in ok:
            per_item.setdefault(r["id"], []).append(r["reasoning_chars"])
        for i, v in per_item.items():
            if base.get(i) and statistics.mean(base[i]) > 0:
                ratios.append(statistics.mean(v) / statistics.mean(base[i]))
        corr = [r["correct"] for r in ok if r["correct"] is not None]
        out[k] = {"n": len(rs), "errors": len(rs) - len(ok),
                  "accuracy": round(sum(corr) / len(corr), 3) if corr else None,
                  "median_reasoning_chars": rc[len(rc) // 2] if rc else 0,
                  "median_completion_tokens": toks[len(toks) // 2] if toks else 0,
                  "mean_completion_tokens": round(sum(toks) / len(toks)) if toks else 0,
                  "cap_hits": sum(r["finish_reason"] == "length" for r in ok),
                  "median_ratio_to_default": round(statistics.median(ratios), 3) if ratios else None}
    return out


def select_levels(cands: Sequence[Mapping], low_ratio: float = 0.4, high_ratio: float = 1.5) -> dict:
    """cands: {"arm", "len", "correct", ...} -> {"medium": c, "low": c | None, "high": c | None, "why": {...}}."""
    good = [c for c in cands if c.get("correct")]
    if not good:
        return {"medium": None, "low": None, "high": None, "why": {"all": "no_correct"}}
    mids = sorted((c for c in good if c["arm"] == "medium"), key=lambda c: c["len"]) or sorted(good,
                                                                                            key=lambda c: c["len"])
    med = mids[(len(mids) - 1) // 2]
    ref = max(med["len"], 1)
    rest = [c for c in good if c is not med]
    low = min(rest, key=lambda c: c["len"], default=None)
    high = max(rest, key=lambda c: c["len"], default=None)
    why = {}
    if low is None or low["len"] > low_ratio * ref:
        why["low"] = "no_separation"
        low = None
    if high is None or high["len"] < high_ratio * ref:
        why["high"] = "no_separation"
        high = None
    return {"medium": med, "low": low, "high": high, "why": why}


async def generate(teacher: Teacher, items: Sequence[Mapping], arms: Sequence[LevelArm] = DEFAULT_ARMS,
                   low_ratio: float = 0.4, high_ratio: float = 1.5, no_think: bool = True,
                   concurrency: int = 8, source: str = "synth_levels") -> list[dict]:
    """items: {"id", "prompt", "verifier": {"type": "math", "answer"}} -> records (one per item; the row is a LIST
    of level rows: one conversation per emitted level). In-flight requests are capped by the client's
    max_concurrency (synth_v0.yaml teachers)."""

    async def one(it):
        u = Usage()
        jobs = [(arm, s) for arm in arms for s in range(arm.samples)]
        reps = await asyncio.gather(*(teacher.ask(_messages(it["prompt"], STEER[arm.name] if arm.steer else None),
                                                  think=True, key=(it["id"], arm.name, s), effort=arm.effort,
                                                  usage=u) for arm, s in jobs))
        cands, drops = [], []
        for (arm, s), rep in zip(jobs, reps):
            m, prob = check_assistant(rep, it["prompt"], True)
            if m is not None and arm.steer:
                prob += note_leak_problems(m["reasoning_content"] or "")
            if m is None or prob:
                drops += prob
                continue
            cands.append({"arm": arm.name, "sample": s, "len": len(m["reasoning_content"] or ""), "msg": m,
                          "correct": is_correct(m["content"], it.get("verifier"))})
        sel = select_levels(cands, low_ratio, high_ratio)
        rows = []
        if sel["medium"] is not None and (sel["low"] or sel["high"]):
            for lvl in LEVELS:
                c = sel[lvl]
                if c is not None:
                    # NO shared group_id: with attention across a group the level variants could copy the
                    # answer from each other (packing track, anneal_packing.md)
                    rows.append(conv_row(f"{it['id']}#{lvl}", source,
                                         messages=
                                         [message("user", it["prompt"]), c["msg"]],
                                         thinking_level=lvl, arm=c["arm"], reasoning_chars=c["len"],
                                         verify={"correct": True}, teacher=teacher.name, item_id=it["id"]))
        nt = None
        if no_think and rows:
            rep = await teacher.ask(_messages(it["prompt"], None), think=False, key=(it["id"], "nothink"), usage=u)
            m, prob = check_assistant(rep, it["prompt"], False)
            nt_ok = m is not None and not prob and is_correct(m["content"], it.get("verifier"))
            nt = bool(nt_ok)
            if nt_ok:
                rows.append(conv_row(f"{it['id']}#no_think", source, [message("user", it["prompt"]), m],
                                     thinking_level="no_think", verify={"correct": True}, teacher=teacher.name,
                                     item_id=it["id"]))
        why = dict(sel["why"])
        drop = [] if rows else ["no_level_separation" if sel["medium"] else "no_correct"]
        rec = record("levels", it["id"], rows, drop, u,
                     n_candidates=len(cands), n_correct=sum(bool(c["correct"]) for c in cands),
                     lens={c["arm"] + str(c["sample"]): c["len"] for c in cands},
                     levels=[r["meta"]["thinking_level"] for r in rows], why=why, no_think_correct=nt,
                     filter_drops=drops)
        return rec

    return await gather_limited([one(it) for it in items], max(1, concurrency))


async def run(teacher: Teacher, aux: Teacher, items: Sequence[Mapping], n: int | None = None, seed: int = 0,
              skip: set = frozenset(), concurrency: int = 8, on_record=None, arms: Sequence | None = None,
              **kw) -> list[dict]:
    """CLI entry (synth_data.py run --gen levels): ``arms`` as dicts ({"name", "effort", "steer", "samples"})."""
    arms = tuple(a if isinstance(a, LevelArm) else LevelArm(**a) for a in (arms or DEFAULT_ARMS))
    todo = [it for it in items if it["id"] not in skip and (it.get("verifier") or {}).get("type") == "math"]
    todo = todo[: n or None]
    out = []
    from ..client import item_scope

    for k in range(0, len(todo), max(1, concurrency)):        # chunks so records stream to disk
        item_scope()   # a transport failure in the chunk taints its dropped records (TransportGuard)
        recs = await generate(teacher, todo[k:k + concurrency], arms, concurrency=concurrency, **kw)
        for r in recs:
            if on_record:
                on_record(r)
        out += recs
    return out
