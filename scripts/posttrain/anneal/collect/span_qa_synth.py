#!/usr/bin/env python3
"""Synthetic span QA from our own corpus documents (G5 synthetic, anneal_groups_v1.yaml G5 extra
`anneal_sources/G5/synthetic/*/megatron-lm`; docs/nucleus_hybrid_posttraining/anneal_data_collection.md §G5).
Prepared, not run at scale: the generate stage needs a teacher endpoint (pool_teacher / synthgen serving).

    # 1. passages: documents of our tokenized corpus (licence-clean pretraining shards, e.g. finepdfs-edu / hplt /
    #    finewiki views) -> passages of 600-2400 characters, one or two per document (CPU)
    span_qa_synth.py passages --shards '<data>/v8ml-fresh/s3/.../shard_*_text_document' --docs 20000 --out P.jsonl
    # 2. generate: K questions per passage with VERBATIM answer spans (teacher, OpenAI-compatible; resumable by id);
    #    --teacher rule = a model-free cloze generator for dry runs / tests only
    span_qa_synth.py generate --passages P.jsonl --url http://HOST:8000/v1 --model teacher --out Q.jsonl
    # 3. assemble: checks (answer is a substring of the passage, short, not inside the question) + unanswerable
    #    candidates: a question of the most similar OTHER passage (hashed bag-of-words cosine in [--sim-lo,
    #    --sim-hi], same language) whose answer does not occur in this passage -> rc items jsonl
    span_qa_synth.py assemble --passages P.jsonl --qa Q.jsonl --out ITEMS.jsonl
    # 4. render + tokenize with the RC renderer (unanswerable share = rc.unanswerable_rate, default 22 %):
    collect_sources.py --spec config/posttrain/anneal_collect/g5_synthetic.yaml --out-root ... (files: ITEMS.jsonl)

Unanswerable = a question about a similar topic that the passage does not answer (not a random question): the
nearest passage by content words, minus near-duplicates (--sim-hi), with the answer string absent from the passage.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import random
import re
import sys
import unicodedata
from typing import Iterator

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect_lib import DEFAULT_TOKENIZER, ROOT, norm_words, read_index, stable_hash  # noqa: E402

PROMPT = """Here is a passage:

<passage>
{passage}
</passage>

Write {k} questions about this passage. Rules:
- Each answer is a short span (1 to 12 words) copied EXACTLY, character for character, from the passage.
- A question must be answerable from the passage alone and must make sense without seeing it (name the subject,
  do not say "the passage" or "the text").
- Do not copy long phrases of the passage into the question; rephrase.
- Cover different parts of the passage. Write the questions in the language of the passage.
Return only JSON: [{{"question": "...", "answer": "..."}}, ...]"""


# ------------------------------------------------------------------------------------------------ passages

def split_passages(text: str, lo: int = 600, hi: int = 2400) -> list[str]:
    """Paragraph-aligned windows of lo..hi characters."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        if len(p) > hi:                         # a long paragraph: cut at sentence ends
            for s in re.split(r"(?<=[.!?])\s+", p):
                if cur and len(cur) + len(s) + 1 > hi:
                    if len(cur) >= lo:
                        out.append(cur)
                    cur = ""
                cur = f"{cur} {s}".strip()
            continue
        if cur and len(cur) + len(p) + 2 > hi:
            if len(cur) >= lo:
                out.append(cur)
            cur = ""
        cur = f"{cur}\n\n{p}" if cur else p
    if len(cur) >= lo:
        out.append(cur)
    return out


def iter_shard_docs(prefixes: list[str], n: int, seed: int) -> Iterator[tuple[str, np.ndarray]]:
    """(doc id, int32 tokens) of n documents sampled across the shards (seeded)."""
    rng = random.Random(seed)
    per = max(1, n // max(1, len(prefixes)))
    for p in prefixes:
        lengths, pointers = read_index(p + ".idx")
        toks = np.memmap(p + ".bin", np.int32, mode="r")
        for d in rng.sample(range(len(lengths)), min(per, len(lengths))):
            a = int(pointers[d]) // 4
            yield f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}#{d}", np.asarray(toks[a:a + lengths[d]])


def cmd_passages(a) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    prefixes = sorted({f[:-4] for g in a.shards for f in glob.glob(g + ".idx")})
    if not prefixes:
        raise SystemExit(f"no shards for {a.shards}")
    n = 0
    with open(a.out, "w") as f:
        for did, ids in iter_shard_docs(prefixes, a.docs, a.seed):
            text = tok.decode(ids[ids != tok.eos_token_id].tolist(), skip_special_tokens=True)
            ps = split_passages(text, a.min_chars, a.max_chars)
            rng = random.Random(stable_hash(did))
            for k in sorted(rng.sample(range(len(ps)), min(a.per_doc, len(ps)))):
                f.write(json.dumps({"id": f"{did}/p{k}", "doc": did, "text": ps[k], "lang": a.lang},
                                   ensure_ascii=False) + "\n")
                n += 1
    print(f"[passages] {n} passages from {len(prefixes)} shards -> {a.out}")


# ------------------------------------------------------------------------------------------------ generate

def rule_questions(passage: str, k: int, key: str) -> list[dict]:
    """Model-free cloze questions (dry runs / tests): a sentence with a number or a capitalized phrase removed."""
    rng = random.Random(stable_hash(key))
    out = []
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if 40 <= len(s.strip()) <= 300]
    rng.shuffle(sents)
    for s in sents:
        m = re.search(r"\b\d[\d,.]*\b", s) or re.search(r"(?<!^)(?<![.!?] )\b[A-Z][a-z]+(?: [A-Z][a-z]+)*", s)
        if not m:
            continue
        ans = m.group(0)
        out.append({"question": "Fill in the blank: " + s[:m.start()] + "____" + s[m.end():], "answer": ans})
        if len(out) == k:
            break
    return out


async def _generate(a) -> None:
    sys.path.insert(0, str(ROOT))
    items = [json.loads(ln) for ln in open(a.passages)]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(ln)["id"] for ln in open(a.out) if ln.strip()}
    todo = [it for it in items if it["id"] not in done][: a.n or None]
    if a.teacher == "rule":
        with open(a.out, "a") as f:
            for it in todo:
                f.write(json.dumps({"id": it["id"], "qas": rule_questions(it["text"], a.k, it["id"]),
                                    "teacher": "rule"}, ensure_ascii=False) + "\n")
        print(f"[generate] rule: {len(todo)} passages -> {a.out}")
        return
    from oellm_autoexp.traces.client import OpenAIClient
    from oellm_autoexp.traces.synth.common import Teacher, gather_limited

    teacher = Teacher(OpenAIClient(a.url, a.model, max_concurrency=a.concurrency), a.model,
                      sampling={"temperature": 0.7, "top_p": 0.95, "max_tokens": 2048})
    lock = asyncio.Lock()
    f = open(a.out, "a")
    stats = {"ok": 0, "no_json": 0}

    async def one(it):
        val, rep = await teacher.ask_json([{"role": "user", "content": PROMPT.format(passage=it["text"], k=a.k)}],
                                          key=(it["id"],))
        qas = [q for q in (val or []) if isinstance(q, dict) and isinstance(q.get("question"), str)
               and isinstance(q.get("answer"), str)]
        stats["ok" if val is not None else "no_json"] += 1
        async with lock:
            f.write(json.dumps({"id": it["id"], "qas": qas, "teacher": a.model,
                                "usage": (rep.usage if rep else None)}, ensure_ascii=False) + "\n")
            f.flush()

    await gather_limited([one(it) for it in todo], a.concurrency)
    f.close()
    print(f"[generate] {stats} -> {a.out}")


# ------------------------------------------------------------------------------------------------ assemble

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().lower()


def check_qa(passage: str, q: str, ans: str, max_words: int = 12) -> str | None:
    """None if the pair is usable, else the reason."""
    q, ans = q.strip(), ans.strip()
    if not q or not ans:
        return "empty"
    if len(ans.split()) > max_words:
        return "long_answer"
    if ans not in passage:
        return "not_verbatim" if _norm(ans) not in _norm(passage) else "whitespace_only_match"
    if _norm(ans) in _norm(q):
        return "answer_in_question"
    if re.search(r"\b(the|this) (passage|text|article)\b", q, re.I):
        return "refers_to_passage"
    if len(norm_words(q)) < 3:
        return "short_question"
    return None


def bow_vectors(texts: list[str], dim: int = 1 << 14) -> np.ndarray:
    """L2-normalized hashed tf-idf (content words >= 4 letters) as float32 rows."""
    rows = []
    df = np.zeros(dim, np.float32)
    for t in texts:
        idx = np.array([stable_hash(w) % dim for w in norm_words(t) if len(w) >= 4], np.int64)
        u, c = np.unique(idx, return_counts=True) if len(idx) else (idx, idx)
        rows.append((u, c.astype(np.float32)))
        df[u] += 1
    idf = np.log((1 + len(texts)) / (1 + df)).astype(np.float32)
    m = np.zeros((len(texts), dim), np.float32)
    for i, (u, c) in enumerate(rows):
        m[i, u] = c * idf[u]
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)
    return m


def cmd_assemble(a) -> None:
    passages = {}
    for ln in open(a.passages):
        it = json.loads(ln)
        passages[it["id"]] = it
    qa = {}
    drops: dict[str, int] = {}
    for ln in open(a.qa):
        r = json.loads(ln)
        p = passages.get(r["id"])
        if p is None:
            continue
        good = []
        for q in r.get("qas") or []:
            why = check_qa(p["text"], q["question"], q["answer"], a.max_answer_words)
            if why:
                drops[why] = drops.get(why, 0) + 1
            else:
                good.append({"question": q["question"].strip(), "answer": q["answer"].strip()})
        if good:
            qa[r["id"]] = good
    ids = sorted(qa)
    negs: dict[str, list[dict]] = {}
    n_neg = 0
    for lang in sorted({passages[i]["lang"] for i in ids}):
        li = [i for i in ids if passages[i]["lang"] == lang]
        for c in range(0, len(li), a.block):
            blk = li[c:c + a.block]
            m = bow_vectors([passages[i]["text"] for i in blk])
            sim = m @ m.T
            for r, pid in enumerate(blk):
                order = np.argsort(-sim[r])
                for j in order[1:]:
                    s = float(sim[r, j])
                    if s < a.sim_lo:
                        break
                    other = blk[j]
                    if s > a.sim_hi or passages[other]["doc"] == passages[pid]["doc"]:
                        continue
                    text = _norm(passages[pid]["text"])
                    cands = [q for q in qa[other] if _norm(q["answer"]) not in text]
                    if cands:
                        q = cands[stable_hash(pid, other) % len(cands)]
                        negs.setdefault(pid, []).append({"question": q["question"], "answer": None,
                                                         "from": other, "sim": round(s, 3)})
                        n_neg += 1
                        if len(negs[pid]) >= a.negs_per_passage:
                            break
    with open(a.out, "w") as f:
        for pid in ids:
            p = passages[pid]
            qas = [{**q, "kind": "span"} for q in qa[pid]] + [{**q, "kind": "none"} for q in negs.get(pid, [])]
            random.Random(stable_hash(pid, "order")).shuffle(qas)
            f.write(json.dumps({"id": pid, "context": p["text"], "lang": p["lang"], "qas": qas},
                               ensure_ascii=False) + "\n")
    n_pos = sum(len(v) for v in qa.values())
    print(json.dumps({"passages": len(ids), "answerable": n_pos, "unanswerable_candidates": n_neg,
                      "candidate_rate": round(n_neg / max(1, n_pos + n_neg), 3), "drops": drops}))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("passages")
    p.add_argument("--shards", action="append", required=True, help="glob of *_text_document prefixes")
    p.add_argument("--docs", type=int, default=1000)
    p.add_argument("--per-doc", type=int, default=2)
    p.add_argument("--min-chars", type=int, default=600)
    p.add_argument("--max-chars", type=int, default=2400)
    p.add_argument("--lang", default="en")
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--passages", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--teacher", default="endpoint", choices=["endpoint", "rule"])
    g.add_argument("--url", default="http://localhost:8000/v1")
    g.add_argument("--model", default="teacher")
    g.add_argument("--k", type=int, default=4, help="questions per passage")
    g.add_argument("--n", type=int, default=0, help="passages this run (0 = all remaining)")
    g.add_argument("--concurrency", type=int, default=128)
    s = sub.add_parser("assemble")
    s.add_argument("--passages", required=True)
    s.add_argument("--qa", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--max-answer-words", type=int, default=12)
    s.add_argument("--sim-lo", type=float, default=0.15, help="min cosine of the negative's source passage")
    s.add_argument("--sim-hi", type=float, default=0.8, help="max cosine (near-duplicates may answer it)")
    s.add_argument("--negs-per-passage", type=int, default=2,
                   help="unanswerable candidates per passage (from its nearest passages); the RC renderer then "
                        "samples them down to rc.unanswerable_rate")
    s.add_argument("--block", type=int, default=2000, help="passages compared at once")
    a = ap.parse_args(argv)
    if a.cmd == "passages":
        cmd_passages(a)
    elif a.cmd == "generate":
        asyncio.run(_generate(a))
    else:
        cmd_assemble(a)


if __name__ == "__main__":
    main()
