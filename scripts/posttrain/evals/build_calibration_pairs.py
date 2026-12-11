#!/usr/bin/env python
"""Build Judge Calibration Bench pairs from two models' responses to the same prompts.

    python scripts/posttrain/evals/build_calibration_pairs.py --out pairs.jsonl \
        --responses MODEL_A=<source> --responses MODEL_B=<source> [--n 300] [--seed 0] \
        [--questions question.jsonl] [--data-dir <chat-eval data>] [--max-words 1500] [--lang en,de]

Sources (auto-detected per file):
- generic JSONL: {id, prompt, response, [lang], [category]};
- a chat-eval task dir (``<run>/<profile>/<task>`` with ``samples.jsonl``; prompts from ``--data-dir``): the
  first sample's visible answer (text after ``</think>``; unclosed thinking / truncated samples skipped);
- Arena-Hard-Auto ``model_answer`` JSONL ({uid, messages}); ``--questions`` (Arena-Hard question.jsonl) adds
  prompt, language and category.

Output: the bench's JSONL import format ``{id, prompt, a, b, lang, category}`` (paste into the bench, or let
Claude write it to the ``items`` collection) and ``<out>.meta.jsonl`` with ``{id, a_model, b_model, a_words,
b_words}``: keep it out of the bench so the labels stay blind. Which model is ``a`` is random per pair
(seeded); identical or empty responses are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

LANGS = {"english": "en", "german": "de", "french": "fr", "spanish": "es", "italian": "it", "chinese": "zh",
         "russian": "ru", "vietnamese": "vi", "japanese": "ja", "korean": "ko", "portuguese": "pt",
         "dutch": "nl", "polish": "pl"}


def _lang(x: str | None) -> str | None:
    return LANGS.get(str(x).lower(), x) if x else x


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.strip()]


def load_source(src: str, questions: dict[str, dict], data_dir: str | None) -> dict[str, dict]:
    """-> {id: {prompt, response, lang, category}}"""
    p = Path(src)
    if p.is_dir():  # chat-eval task dir
        from chatevals.parsers import split_reasoning
        from chatevals.tasks import get_task

        task = get_task(p.name)
        if not data_dir:
            raise SystemExit(f"{src}: a chat-eval task dir needs --data-dir")
        recs = {r["id"]: r for r in task.load(data_dir)}
        out = {}
        for row in _jsonl(p / "samples.jsonl"):
            if not row.get("samples") or row["id"] not in recs:
                continue
            s = row["samples"][0]
            parsed = split_reasoning(s["text"], s.get("finish_reason"), thinking=True)
            if not parsed.think_closed or s.get("finish_reason") == "length":
                continue
            rec = recs[row["id"]]
            req = task.build(rec, "chat")
            prompt = "\n\n".join(m["content"] for m in (req.messages or []) if m["role"] == "user")
            out[row["id"]] = {"prompt": prompt, "response": parsed.answer, "lang": _lang(rec.get("lang")),
                              "category": rec.get("category") or task.name}
        return out
    rows = _jsonl(p)
    out = {}
    for r in rows:
        if "uid" in r and "messages" in r:  # Arena-Hard model_answer
            c = r["messages"][-1]["content"]
            ans = c.get("answer", "") if isinstance(c, dict) else str(c)
            q = questions.get(r["uid"], {})
            prompt = q.get("prompt") or next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
            out[r["uid"]] = {"prompt": prompt, "response": ans, "lang": _lang(q.get("language")),
                             "category": q.get("category")}
        else:
            out[str(r["id"])] = {"prompt": r["prompt"], "response": r["response"], "lang": _lang(r.get("lang")),
                                 "category": r.get("category")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--responses", action="append", required=True, help="NAME=source (exactly two)")
    ap.add_argument("--questions", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-words", type=int, default=1500, help="skip pairs with a longer response")
    ap.add_argument("--lang", default=None, help="comma list of language codes to keep")
    ap.add_argument("--category", default=None, help="comma list of categories to keep")
    ap.add_argument("--id-prefix", default="cal")
    args = ap.parse_args(argv)
    if len(args.responses) != 2:
        raise SystemExit("--responses twice: NAME_A=source NAME_B=source")
    questions = {q["uid"]: q for q in _jsonl(Path(args.questions))} if args.questions else {}
    (na, sa), (nb, sb) = (x.split("=", 1) for x in args.responses)
    ra, rb = load_source(sa, questions, args.data_dir), load_source(sb, questions, args.data_dir)
    langs = set(args.lang.split(",")) if args.lang else None
    cats = set(args.category.split(",")) if args.category else None
    rng = random.Random(args.seed)
    ids = sorted(set(ra) & set(rb))
    rng.shuffle(ids)
    pairs, meta, skipped = [], [], {"identical_or_empty": 0, "too_long": 0, "filtered": 0}
    for i in ids:
        x, y = ra[i], rb[i]
        if not x["response"].strip() or not y["response"].strip() or x["response"].strip() == y["response"].strip():
            skipped["identical_or_empty"] += 1
            continue
        if max(len(x["response"].split()), len(y["response"].split())) > args.max_words:
            skipped["too_long"] += 1
            continue
        lang, cat = x.get("lang") or y.get("lang") or "en", x.get("category") or y.get("category")
        if (langs and lang not in langs) or (cats and cat not in cats):
            skipped["filtered"] += 1
            continue
        flip = rng.random() < 0.5
        (ma, a), (mb, b) = ((nb, y), (na, x)) if flip else ((na, x), (nb, y))
        pid = f"{args.id_prefix}-" + hashlib.sha1(f"{i}|{na}|{nb}".encode()).hexdigest()[:12]
        pairs.append({"id": pid, "prompt": x["prompt"], "a": a["response"], "b": b["response"], "lang": lang,
                      "category": cat or "chat"})
        meta.append({"id": pid, "source_id": i, "a_model": ma, "b_model": mb,
                     "a_words": len(a["response"].split()), "b_words": len(b["response"].split())})
        if args.n and len(pairs) >= args.n:
            break
    out = Path(args.out)
    out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    out.with_suffix(".meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))
    print(json.dumps({"pairs": len(pairs), "common_ids": len(ids), "skipped": skipped,
                      "a_is": {na: sum(m["a_model"] == na for m in meta), nb: sum(m["a_model"] == nb for m in meta)}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
