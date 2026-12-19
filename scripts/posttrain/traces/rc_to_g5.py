#!/usr/bin/env python3
"""RC records -> G5 RC items (docs/nucleus_hybrid_posttraining/rc_longctx_tools_wave2.md §6; cooldown_2t_plan.md §8).

The label-checked questions of ``RcGenerator`` / ``LongDocGenerator`` records are also plain-text span-QA items for
the anneal's G5 group (``config/posttrain/anneal_collect/g5_synthetic.yaml``, adapter ``rc_items``: one context + its
questions, answer = a VERBATIM span or null = unanswerable). The labels do not depend on the teacher's answers, so
kept AND dropped records contribute (a question removed by the label checks does not).

    rc_to_g5.py --records '<synth_cool2t_v1>/rc_*/shards/*/rc.jsonl' --items '<_items_cool2t>/rc_*/S*.jsonl' \
        --out <data>/posttrain/spanqa_rc_v1/items.jsonl

Per item: context = the passages / documents joined (titles as headings). Answerable questions of the extractive
kinds (extract / distractor / table_lookup / detail) whose reference answer occurs verbatim in the context -> span;
unanswerable questions that survived the label checks (blind answerer said NOT_IN_TEXT, or the adjudication said
"no") -> null. Items with no usable question are skipped. The G5 renderer sets the unanswerable rate itself.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import sys
from pathlib import Path
from typing import Iterable, Iterator, Mapping

SPAN_KINDS = frozenset({"extract", "distractor", "table_lookup", "detail"})


def _rows(paths: Iterable[str]) -> Iterator[dict]:
    for p in paths:
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def context_of(item: Mapping) -> str:
    units = item.get("passages") or item.get("docs") or []
    parts = []
    for u in units:
        t = (u.get("title") or "").strip()
        parts.append(f"{t}\n{u['text'].strip()}" if t else u["text"].strip())
    return "\n\n".join(parts)


def g5_item(rec: Mapping, item: Mapping) -> dict | None:
    m = rec.get("meta") or {}
    ctx = context_of(item)
    drops = {str(k) for k in (m.get("label_drops") or {})}
    blind = m.get("blind") or {}
    qas = []
    for q in m.get("questions") or []:
        i = str(q.get("i"))
        if i in drops:
            continue
        if q.get("answerable"):
            a = str(q.get("answer") or "").strip().rstrip(".")
            if q.get("kind") in SPAN_KINDS and a and a in ctx:
                qas.append({"question": q["question"], "answer": a, "kind": "span"})
        else:
            b = blind.get(i) or {}
            if b.get("absent") or str(b.get("adjudicated") or "") == "no":
                qas.append({"question": q["question"], "answer": None, "kind": "none"})
    if not qas:
        return None
    return {"id": f"rcg5/{item['id']}", "context": ctx, "lang": item.get("lang") or m.get("lang") or "en",
            "title": "", "qas": qas, "sources": [{k: u.get(k) for k in ("id", "url", "licence")}
                                                for u in item.get("passages") or item.get("docs") or []]}


def convert(records: Iterable[Mapping], items: Mapping[str, Mapping]) -> Iterator[dict]:
    seen = set()
    for r in records:
        iid = str(r.get("item_id") or r.get("id"))
        if iid in seen or iid not in items:
            continue
        seen.add(iid)
        out = g5_item(r, items[iid])
        if out:
            yield out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items = {str(it["id"]): it for it in _rows(sorted({f for g in a.items for f in glob.glob(g)}))}
    recs = _rows(sorted({f for g in a.records for f in glob.glob(g)}))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = q = u = 0
    with open(a.out, "w") as fo:
        for it in convert(recs, items):
            fo.write(json.dumps(it, ensure_ascii=False) + "\n")
            n += 1
            q += len(it["qas"])
            u += sum(x["answer"] is None for x in it["qas"])
    print(json.dumps({"items": n, "questions": q, "unanswerable": u}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
