"""Long-context QA over REAL documents: multi-turn questions that need synthesis across a document, answered at
a reasonable length (no RULER templates, no 1-token answers, no document echoes).

Documents: long PDFs from FinePDFs (ODC-BY; the pretraining source of G1 / G7) in English and EU languages,
8k-56k tokens so a conversation (document + 2-3 questions + answers) fits one 64k sequence. :func:`fetch_finepdfs_docs`
range-reads row groups of the parquet files (no full shard download; FinePDFs or FinePDFs-Edu at a pinned revision). Other licence-clean long documents
(Wikipedia articles from the netem store, public-domain books) fit the same ``{"id", "text", "lang"}`` items.

Per document:
1. the aux teacher (thinking off) writes ``n_questions`` questions as JSON, each needing information from at
   least two distant parts of the document (compare, aggregate, causal chain, timeline, summarize an aspect),
   answerable from the document alone, in the document's language;
2. the teacher answers them as ONE multi-turn conversation (user 1 = document + question 1, then one question
   per turn; ``think_frac`` of the conversations in think mode); the document stays in the first user turn so
   turns 2+ are prefix-cache hits;
3. one judge call (aux, thinking off) on document + all Q/A pairs: supported by the document, complete, uses
   several parts. The conversation keeps the longest prefix of turns that pass (judge + length: at least
   ``min_answer_words`` words, at most ``max_answer_chars`` characters -- the hub's > 8k-char echo trap -- +
   language + loop checks); conversations with no passing turn are dropped.
Many answer tokens per document also raise the loss fraction that made B7 nearly gradient-free
(anneal_hub_actions.md §1).
"""

from __future__ import annotations

import random
from typing import Iterator, Mapping, Sequence

from ..schema import stable_hash
from .common import Usage, check_assistant, conv_row, lang_name, message, record, run_items

FINEPDFS_LANG = {"eng_Latn": "en", "deu_Latn": "de", "fra_Latn": "fr", "spa_Latn": "es", "ita_Latn": "it",
                 "nld_Latn": "nl", "pol_Latn": "pl", "por_Latn": "pt", "swe_Latn": "sv", "ces_Latn": "cs"}


FINEPDFS_REPO = "HuggingFaceFW/finepdfs"
# FinePDFs-Edu (the top 10 % of FinePDFs by the edu classifier): ~10 docs per row group pass the default filter
# (8k-56k tokens, not truncated, mean edu >= 2) against ~1 in FinePDFs, so 3,000 docs read ~300 row groups
FINEPDFS_EDU_REPO = "HuggingFaceFW/finepdfs-edu"


def fetch_finepdfs_docs(lang: str, n: int, min_tokens: int = 8000, max_tokens: int = 56000, min_edu: float = 2.0,
                        files: int = 2, seed: int = 0, repo: str = FINEPDFS_REPO, revision: str | None = None,
                        rounds: int = 1, skip_ids: set | None = None) -> Iterator[dict]:
    """Up to ``n`` documents of FinePDFs ``lang`` (e.g. eng_Latn) with token_count in range, not truncated, a
    mean FineWeb-Edu score >= min_edu. Reads one random row group of each of the first ``files`` train files
    per round (``rounds`` passes, no row group twice); the metadata columns first, the text only of row groups
    with a new candidate. ``repo`` / ``revision`` pin the dataset (FinePDFs or FinePDFs-Edu); ids in
    ``skip_ids`` are skipped and not counted (resume an append-only file)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    import time

    fs = HfFileSystem()
    rng = random.Random(stable_hash(seed, lang))
    root = f"datasets/{repo}{'@' + revision if revision else ''}/data/{lang}/train"
    paths = sorted(p for p in fs.ls(root, detail=False) if p.endswith(".parquet"))[:files]
    meta_cols = ("id", "token_count", "is_truncated", "fw_edu_scores")
    skip = set(skip_ids or ())
    seen_rg: set = set()
    num_rgs: dict = {}

    def read(path, rg, cols):
        # HF range reads fail transiently (closed client, 5xx): retry with a fresh file system
        nonlocal fs
        for attempt in range(6):
            try:
                pf = pq.ParquetFile(fs.open(path, block_size=8 << 20))
                num_rgs[path] = pf.metadata.num_row_groups
                if rg is None:
                    return None
                names = pf.schema_arrow.names
                return pf.read_row_group(rg, columns=[c for c in cols if c in names]).to_pylist()
            except Exception:  # noqa: BLE001
                if attempt == 5:
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))
                fs = HfFileSystem(skip_instance_cache=True)

    got = 0
    for _ in range(rounds):
        for path in paths:
            if path not in num_rgs:
                read(path, None, ())
            free = [g for g in range(num_rgs[path]) if (path, g) not in seen_rg]
            if not free:
                continue
            rg = rng.choice(free)
            seen_rg.add((path, rg))
            meta = read(path, rg, meta_cols)
            keep = []
            for i, r in enumerate(meta):
                tc = r.get("token_count") or 0
                edu = r.get("fw_edu_scores") or []
                edu_mean = sum(edu) / len(edu) if edu else 0.0
                if not (min_tokens <= tc <= max_tokens) or r.get("is_truncated") or edu_mean < min_edu:
                    continue
                keep.append((i, tc, edu_mean))
            order = list(range(len(keep)))
            rng.shuffle(order)
            keep = [keep[j] for j in order]
            doc_id = lambda i: f"finepdfs:{lang}:{meta[i]['id']}"  # noqa: E731
            if not any(doc_id(i) not in skip for i, _, _ in keep):
                continue
            text = read(path, rg, ("text", "url"))
            for i, tc, edu_mean in keep:
                if doc_id(i) in skip:
                    continue
                yield {"id": doc_id(i), "text": text[i]["text"], "url": text[i].get("url"), "token_count": tc,
                       "lang": FINEPDFS_LANG.get(lang, lang[:2]), "edu": round(edu_mean, 2),
                       "licence": "odc-by (FinePDFs; CommonCrawl terms of use)",
                       "source": f"{repo.split('/')[-1].replace('-', '_')}_{lang}", "repo": repo,
                       "revision": revision, "file": path, "row_group": rg}
                got += 1
                if got >= n:
                    return


QUESTIONS = """Below is a long document. Write {k} questions a reader might ask an assistant about it.

Requirements for every question:
- It can be answered from the document alone, but ONLY by combining information from at least two different, distant parts of the document (compare, aggregate, trace a cause or a sequence of events, summarize one aspect across sections, reconcile two statements).
- It is not a yes/no question, not a single-sentence lookup, and does not quote the document at length.
- It needs an answer of a few sentences to a few paragraphs.
- Write it in {lang}, as a natural user question.
Return one JSON object and nothing else:
{{"questions": [{{"question": "...", "parts": "<which parts of the document it needs, briefly>"}}, ...]}}

DOCUMENT:
<<<
{doc}
>>>"""

JUDGE = """You check answers about a document. For each numbered question-answer pair decide:
supported = every claim in the answer is supported by the document (no invented facts);
complete = the answer fully addresses the question;
multi_part = answering it really required combining several parts of the document.
Return one JSON object and nothing else: {{"verdicts": [{{"i": 1, "supported": true/false, "complete": true/false, "multi_part": true/false}}, ...]}}

DOCUMENT:
<<<
{doc}
>>>

{pairs}"""

LAYOUTS = ["{doc}\n\n{q}", "{q}\n\n{doc}", "Here is a document:\n\n{doc}\n\nQuestion: {q}",
           "Read the following text and answer my question.\n\nText:\n{doc}\n\nQuestion: {q}"]


def first_turn(doc: str, q: str, rng: random.Random) -> str:
    return rng.choice(LAYOUTS).format(doc=doc.strip(), q=q.strip())


def passing_prefix(n_turns: int, verdicts: Sequence[Mapping] | None, local_ok: Sequence[bool],
                   need_multi_part: bool = False) -> int:
    """Number of leading turns that pass the judge and the local checks."""
    by_i = {int(v.get("i", -1)): v for v in (verdicts or []) if isinstance(v, Mapping)}
    k = 0
    for i in range(n_turns):
        v = by_i.get(i + 1)
        ok = local_ok[i] and v is not None and v.get("supported") and v.get("complete") and \
            (v.get("multi_part") or not need_multi_part)
        if not ok:
            break
        k += 1
    return k


async def run(teacher, aux, items: Sequence[Mapping], n: int | None = None, seed: int = 0, skip: set = frozenset(),
              concurrency: int = 4, on_record=None, n_questions: int = 3, think_frac: float = 0.5,
              min_answer_words: int = 60, max_answer_chars: int = 8000, need_multi_part: bool = False,
              max_doc_chars: int = 240000, **_) -> list[dict]:
    pool = [it for it in items if it.get("text") and len(it["text"]) <= max_doc_chars]

    async def one(it):
        u = Usage()
        lang = it.get("lang") or "en"
        doc = it["text"]
        val, _ = await aux.ask_json([{"role": "user", "content": QUESTIONS.format(k=n_questions, lang=lang_name(lang),
                                                                                  doc=doc)}],
                                    key=(it["id"], "questions"), usage=u, role="question_writer", max_tokens=1500)
        qlist = val.get("questions", []) if isinstance(val, dict) else (val if isinstance(val, list) else [])
        qs = [str(q.get("question", "")).strip() for q in qlist if isinstance(q, dict)]
        qs = [q for q in qs if q][:n_questions]
        if not qs:
            return record("longctx", it["id"], None, ["no_questions"], u, lang=lang, doc_tokens=it.get("token_count"))
        rng = random.Random(stable_hash(seed, it["id"], "lc"))
        think = rng.random() < think_frac
        msgs: list[dict] = []
        local_ok, probs = [], []
        for i, q in enumerate(qs):
            msgs.append(message("user", first_turn(doc, q, rng) if i == 0 else q))
            rep = await teacher.ask([{"role": m["role"], "content": m["content"]} for m in msgs], think=think,
                                    key=(it["id"], "answer", i), usage=u)
            m, prob = check_assistant(rep, doc + "\n" + q, think, lang)
            if m is None:
                probs += [f"turn{i + 1}:{p}" for p in prob]
                msgs.pop()
                break
            words = len(m["content"].split())
            if words < min_answer_words:
                prob.append("short_answer")
            if len(m["content"]) > max_answer_chars:
                prob.append("long_answer")
            probs += [f"turn{i + 1}:{p}" for p in prob]
            local_ok.append(not prob)
            msgs.append(m)
        n_turns = len(local_ok)
        pairs = "\n\n".join(f"QUESTION {i + 1}: {qs[i]}\nANSWER {i + 1}: {msgs[2 * i + 1]['content']}"
                            for i in range(n_turns))
        verdicts = None
        if n_turns:
            jv, _ = await aux.ask_json([{"role": "user", "content": JUDGE.format(doc=doc, pairs=pairs)}],
                                       key=(it["id"], "judge"), usage=u, role="judge", max_tokens=800)
            verdicts = (jv or {}).get("verdicts") if isinstance(jv, dict) else None
        keep = passing_prefix(n_turns, verdicts, local_ok, need_multi_part)
        drop = [] if keep else (probs or ["judge_failed" if verdicts else "no_verdict"])
        row = conv_row(f"{it['id']}#longctx", "synth_longctx", msgs[: 2 * keep], language=lang, doc_id=it["id"],
                       doc_url=it.get("url"), doc_tokens=it.get("token_count"), licence=it.get("licence"),
                       questions=qs[:keep], teacher=teacher.name,
                       thinking_level="medium" if think else "no_think") if keep else None
        return record("longctx", it["id"], row, drop, u, lang=lang, doc_tokens=it.get("token_count"),
                      turns_answered=n_turns, turns_kept=keep, think=think, verdicts=verdicts, turn_problems=probs)

    return await run_items(pool, n, skip, concurrency, on_record, one)
