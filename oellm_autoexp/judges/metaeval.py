"""Judge meta-evaluation against human labels (Judge Calibration Bench) and public judge benchmarks.

Export format of the Judge Calibration Bench (``judge-calibration-export/v1``; produced from the artifact
database collections ``items/<pair id>`` and ``labels/<labeller uid>/items/<pair id>``)::

    {"format": "judge-calibration-export/v1", "artifact": "<url>", "exported_at": "<iso time>",
     "items":  [{"id": "<pair id>", "prompt": "...", "a": "...", "b": "...", "lang": "en", "category": "chat"}],
     "labels": [{"labeller": "<uid>", "id": "<pair id>", "v": "a" | "b" | "tie" | "bad", "conf": 2,
                 "reasons": ["correctness", ...], "note": "...", "swapped": false}]}

The raw collection shape is accepted too: ``"items": {"<id>": {...}}`` and
``"labels": {"<uid>": {"items": {"<id>": {...}}}}`` (or ``{"<uid>": {"<id>": {...}}}``). ``v`` is canonical
(a = the item's ``a``); ``swapped`` = the labeller saw b on the left. ``bad`` = both responses bad.

Judge results: JSONL rows of ``pairwise.PairResult.row()`` ({id, verdict_ab, verdict_ba, score_a, consistent,
final, ...}). Public-benchmark pairs carry a gold label instead of human labels: {id, prompt, a, b, gold:
"a" | "b", source}.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import stats as S

VERDICTS = ("a", "b", "tie", "bad")


def load_export(path: str | Path) -> tuple[dict[str, dict], dict[str, dict[str, dict]]]:
    """-> (items by id, labels[id][labeller] = label row)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    fmt = d.get("format", "judge-calibration-export/v1")
    if not str(fmt).startswith("judge-calibration-export/"):
        raise ValueError(f"unknown export format {fmt!r}")
    raw_items = d.get("items", [])
    if isinstance(raw_items, Mapping):
        raw_items = [{"id": k, **v} for k, v in raw_items.items()]
    items = {str(it["id"]): dict(it) for it in raw_items if not str(it["id"]).startswith("example-")}
    labels: dict[str, dict[str, dict]] = defaultdict(dict)
    raw_labels = d.get("labels", [])
    if isinstance(raw_labels, Mapping):
        flat = []
        for uid, per in raw_labels.items():
            per = per.get("items", per) if isinstance(per, Mapping) else {}
            flat += [{"labeller": uid, "id": pid, **row} for pid, row in per.items()]
        raw_labels = flat
    for row in raw_labels:
        v = str(row.get("v", "")).lower()
        pid = str(row["id"])
        if v not in VERDICTS or pid not in items:
            continue
        labels[pid][str(row["labeller"])] = {**row, "v": v}
    return items, dict(labels)


def majority(votes: Sequence[str]) -> str | None:
    """Most frequent verdict; None when the top two are tied (a split item)."""
    if not votes:
        return None
    c = Counter(votes).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None
    return c[0][0]


def three_class(v: str | None) -> str | None:
    return "tie" if v == "bad" else v


def _longer(item: Mapping[str, Any]) -> str | None:
    la, lb = len(item["a"].split()), len(item["b"].split())
    return None if la == lb else ("a" if la > lb else "b")


def human_summary(items: Mapping[str, dict], labels: Mapping[str, Mapping[str, dict]]) -> dict[str, Any]:
    per_item = {pid: [three_class(r["v"]) for r in labs.values()] for pid, labs in labels.items()}
    multi = [v for v in per_item.values() if len(v) >= 2]
    # leave-one-out: each label vs the majority of the other labels of the item (the human ceiling)
    loo_hits, loo_n = 0, 0
    for votes in multi:
        for i, v in enumerate(votes):
            m = majority(votes[:i] + votes[i + 1:])
            if m is not None:
                loo_n += 1
                loo_hits += int(m == v)
    # position bias: share of decisive labels for the response displayed on the left
    left = dec = 0
    longer_hits = longer_n = 0
    for pid, labs in labels.items():
        for r in labs.values():
            if r["v"] in ("a", "b"):
                dec += 1
                shown_left = "b" if r.get("swapped") else "a"
                left += int(r["v"] == shown_left)
                lg = _longer(items[pid])
                if lg:
                    longer_n += 1
                    longer_hits += int(r["v"] == lg)
    return {"items_labelled": len(labels), "labels": sum(len(v) for v in labels.values()),
            "labellers": len({u for labs in labels.values() for u in labs}),
            "items_multi": len(multi), "fleiss_kappa": S.fleiss_kappa(multi),
            "loo_accuracy": loo_hits / loo_n if loo_n else None, "loo_n": loo_n,
            "left_share": left / dec if dec else None,
            "longer_share": longer_hits / longer_n if longer_n else None,
            "verdict_counts": dict(Counter(r["v"] for labs in labels.values() for r in labs.values()))}


def agreement(judge_rows: Iterable[Mapping[str, Any]], gold: Mapping[str, str | None],
              items: Mapping[str, Mapping[str, Any]], groups: Sequence[str] = ("lang", "category"),
              n_boot: int = 1000) -> dict[str, Any]:
    """Judge vs a gold label per item (human majority, or a benchmark label).

    - ``accuracy3``: three-class (a / b / tie) agreement with the gold label;
    - ``accuracy_decisive``: on items with a decisive gold label (a / b): judge picks the same side (a judge
      tie counts as half), the number public judge benchmarks report;
    - ``kappa3``: Cohen's kappa over a / b / tie;
    - ``swap_consistency``: both orders prefer the same side;
    - ``position_a_share``: share of decisive single-order verdicts that favour the first-shown answer;
    - ``longer_share`` (judge picks the longer response, decisive) and ``spearman_len``
      (len_a - len_b vs score_a) as length-bias measures.
    """
    rows = [r for r in judge_rows if str(r["id"]) in gold and gold[str(r["id"])] is not None]
    out: dict[str, Any] = {"n": len(rows)}
    if not rows:
        return out

    def dec_acc(rs: Sequence[Mapping[str, Any]]) -> float | None:
        vals = []
        for r in rs:
            g = gold[str(r["id"])]
            if g not in ("a", "b") or r.get("score_a") is None:
                continue
            s = r["score_a"] if g == "a" else 1 - r["score_a"]
            vals.append(1.0 if s > 0.5 else 0.5 if s == 0.5 else 0.0)
        return S.mean(vals)

    def acc3(rs):
        vals = [float(r.get("final") == three_class(gold[str(r["id"])])) for r in rs]
        return S.mean(vals)

    out["accuracy3"] = acc3(rows)
    out["accuracy3_ci"] = S.bootstrap_ci(rows, acc3, n_boot)
    out["accuracy_decisive"] = dec_acc(rows)
    out["accuracy_decisive_ci"] = S.bootstrap_ci(rows, dec_acc, n_boot)
    out["n_decisive"] = sum(1 for r in rows if gold[str(r["id"])] in ("a", "b"))
    out["kappa3"] = S.cohen_kappa([r.get("final") for r in rows],
                                  [three_class(gold[str(r["id"])]) for r in rows])
    cons = [r["consistent"] for r in rows if r.get("consistent") is not None]
    out["swap_consistency"] = S.mean([float(c) for c in cons])
    out["unparsed"] = sum(1 for r in rows if r.get("score_a") is None)
    first = n_dec = 0
    for r in rows:
        for v, flipped in ((r.get("verdict_ab"), False), (r.get("verdict_ba"), True)):
            if v is None or v in ("C", "A=B", "B=A"):
                continue
            n_dec += 1
            # canonical "A..." = a preferred; in the swapped order a was shown second
            pref_a = v.startswith("A")
            first += int(pref_a != flipped)
    out["position_a_share"] = first / n_dec if n_dec else None
    dl, sc, lh, ln = [], [], 0, 0
    for r in rows:
        it = items.get(str(r["id"]))
        if not it or r.get("score_a") is None:
            continue
        dl.append(len(it["a"].split()) - len(it["b"].split()))
        sc.append(r["score_a"])
        lg = _longer(it)
        if lg and r.get("final") in ("a", "b"):
            ln += 1
            lh += int(r["final"] == lg)
    out["spearman_len"] = S.spearman(dl, sc)
    out["longer_share"] = lh / ln if ln else None
    gold_long = [gold[str(r["id"])] == _longer(items[str(r["id"])]) for r in rows
                 if str(r["id"]) in items and gold[str(r["id"])] in ("a", "b") and _longer(items[str(r["id"])])]
    out["gold_longer_share"] = S.mean([float(x) for x in gold_long])
    for key in groups:
        by: dict[str, list] = defaultdict(list)
        for r in rows:
            g = (items.get(str(r["id"])) or {}).get(key)
            if g is not None:
                by[str(g)].append(r)
        if len(by) > 1:
            out[f"by_{key}"] = {g: {"n": len(rs), "accuracy_decisive": dec_acc(rs), "accuracy3": acc3(rs)}
                                for g, rs in sorted(by.items())}
    return out


def human_gold(labels: Mapping[str, Mapping[str, dict]], min_labels: int = 1,
               min_conf: float | None = None) -> dict[str, str | None]:
    out = {}
    for pid, labs in labels.items():
        votes = [r["v"] for r in labs.values()
                 if min_conf is None or float(r.get("conf") or 0) >= min_conf]
        if len(votes) >= min_labels:
            out[pid] = majority(votes)
    return out


def report_markdown(name: str, res: Mapping[str, Any], human: Mapping[str, Any] | None = None) -> str:
    def f(x, pct=True):
        if x is None:
            return "-"
        if isinstance(x, (tuple, list)):
            return "[" + ", ".join(f(v, pct) for v in x) + "]"
        return f"{100 * x:.1f}" if pct else f"{x:.3f}"

    lines = [f"## {name}", "",
             "| n | decisive acc | 95% CI | 3-class acc | kappa | swap-consistent | pos-A share | "
             "longer share (judge / gold) | spearman(len) | unparsed |", "|---|---|---|---|---|---|---|---|---|---|",
             f"| {res.get('n')} | {f(res.get('accuracy_decisive'))} | {f(res.get('accuracy_decisive_ci'))} | "
             f"{f(res.get('accuracy3'))} | {f(res.get('kappa3'), False)} | {f(res.get('swap_consistency'))} | "
             f"{f(res.get('position_a_share'))} | {f(res.get('longer_share'))} / {f(res.get('gold_longer_share'))} | "
             f"{f(res.get('spearman_len'), False)} | {res.get('unparsed', '-')} |"]
    for key in [k for k in res if k.startswith("by_")]:
        parts = ", ".join(f"{g} {f(v['accuracy_decisive'])} (n {v['n']})" for g, v in res[key].items())
        lines.append(f"\n{key[3:]}: {parts}")
    if human:
        lines += ["", f"Humans: {human['labels']} labels by {human['labellers']} labellers on "
                      f"{human['items_labelled']} items; Fleiss kappa {f(human['fleiss_kappa'], False)}, "
                      f"leave-one-out accuracy {f(human['loo_accuracy'])} (n {human['loo_n']}), left-shown share "
                      f"{f(human['left_share'])}, longer share {f(human['longer_share'])}."]
    return "\n".join(lines) + "\n"
