"""Source adapters of the anneal collectors: raw HF rows -> ``Doc`` (math solutions, chat) or ``RCItem`` (one
context with its questions; rendered by rc_render.py). Train splits only -- the files of each SourceSpec select them.

Each adapter: ``fn(src: SourceSpec, files: list[str]) -> Iterator[Doc | RCItem]``.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import random
import re
from typing import Iterator

from collect_lib import Doc, SourceSpec, iter_jsonl, iter_parquet, pick, stable_hash


@dataclasses.dataclass
class QA:
    question: str
    answer: str | None                  # None = genuinely unanswerable from the context
    kind: str = "span"                  # span / free / yes_no / none


@dataclasses.dataclass
class RCItem:
    id: str                             # context id
    context: str
    qas: list[QA]
    title: str = ""
    lang: str = "en"


# ------------------------------------------------------------------------------------------------ G2e math

MATH_TEMPLATES = [
    ("Question: {q}\nAnswer: ", "{s}"),
    ("Problem: {q}\n\nSolution: ", "{s}"),
    ("{q}\n\nStep-by-step solution:\n", "{s}"),
    ("Q: {q}\nA: Let's think step by step. ", "{s}"),
]


def _math_doc(key: str, q: str, sol: str, meta: dict, templates=MATH_TEMPLATES) -> Doc:
    head, body = pick(templates, key, "tpl")
    head = head.format(q=q.strip())
    sol = body.format(s=sol.strip())
    return Doc(id=key, text=head + sol, spans=[(len(head), len(head) + len(sol))], decon_text=q, meta=meta)


_CALC = re.compile(r"<<[^>]*>>")


def gsm8k(src: SourceSpec, files: list[str]) -> Iterator[Doc]:
    """openai/gsm8k main/train: human solutions; the calculator annotations <<a*b=c>> removed, '#### x' ->
    'The answer is x.' (the MGSM / GSM8K CoT answer convention)."""
    for i, r in enumerate(iter_parquet(files)):
        body, _, ans = r["answer"].rpartition("####")
        sol = _CALC.sub("", body).strip() + f"\nThe answer is {ans.strip()}."
        yield _math_doc(f"gsm8k-{i}", r["question"], sol, {"answer": ans.strip()})


def hendrycks_math(src: SourceSpec, files: list[str]) -> Iterator[Doc]:
    """EleutherAI/hendrycks_math */train: the official (human) AoPS-style solutions with \\boxed answers."""
    for f in files:
        sub = f.split("/")[-2]
        for i, r in enumerate(iter_parquet([f])):
            yield _math_doc(f"math-{sub}-{i}", r["problem"], r["solution"], {"level": r.get("level"), "type": sub})


def aqua_rat(src: SourceSpec, files: list[str]) -> Iterator[Doc]:
    """deepmind/aqua_rat raw/train: crowd-written rationales of multiple-choice word problems."""
    for i, r in enumerate(iter_parquet(files)):
        opts = "\n".join(o.replace(")", ") ", 1) if ")" in o[:3] else o for o in r["options"])
        q = f"{r['question'].strip()}\nOptions:\n{opts}"
        sol = r["rationale"].strip()
        if not re.search(r"answer\s*(is|:)?\s*\(?" + re.escape(r["correct"]), sol[-80:], re.I):
            sol += f"\nThe answer is {r['correct']}."
        yield _math_doc(f"aqua-{i}", q, sol, {"answer": r["correct"]})


def omr_cot(src: SourceSpec, files: list[str]) -> Iterator[Doc]:
    """nvidia/OpenMathReasoning cot: the written solution AFTER </think> (R1 / QwQ-32B summaries: concise worked
    solutions, not the long traces); problems with an extracted answer only, one solution per problem (the first
    generator of options.generators in file order), at most options.max_solution_chars."""
    o = src.options
    gens = set(o.get("generators", ["DeepSeek-R1", "QwQ-32B"]))
    types = set(o.get("problem_types", ["has_answer_extracted"]))
    max_chars = int(o.get("max_solution_chars", 6000))
    seen: set[int] = set()
    cols = ["problem", "generated_solution", "generation_model", "problem_type", "expected_answer", "problem_source"]
    for r in iter_parquet(files, cols):
        if r["generation_model"] not in gens or r["problem_type"] not in types:
            continue
        h = stable_hash(r["problem"])
        if h in seen:
            continue
        sol = r["generated_solution"]
        if "</think>" not in sol:
            continue
        sol = sol.split("</think>", 1)[1].strip()
        if not sol or len(sol) > max_chars or "<think>" in sol:
            continue
        seen.add(h)
        yield _math_doc(f"omr-{h:x}", r["problem"], sol, {"generator": r["generation_model"],
                                                          "problem_source": r["problem_source"]})


# ------------------------------------------------------------------------------------------------ chat (G4 IF)

def chat_messages(src: SourceSpec, files: list[str]) -> Iterator[Doc]:
    """Rows with ``messages`` (a list, or its Python / JSON repr as in Nemotron-Instruction-Following-Chat-v1),
    optional row filters options.where {field: [allowed values]}; reasoning_content kept (think rows), empty
    system turns dropped. Rendered later by the SFT ChatML renderer, UNMASKED (G4 extra)."""
    where = src.options.get("where", {})
    rows = iter_parquet(files) if files and files[0].endswith(".parquet") else iter_jsonl(files)
    for i, r in enumerate(rows):
        if any(r.get(k) not in v for k, v in where.items()):
            continue
        m = r.get("messages")
        if isinstance(m, str):
            try:
                m = json.loads(m)
            except json.JSONDecodeError:
                m = ast.literal_eval(m)
        conv = []
        for x in m or []:
            if x.get("role") == "system" and not (x.get("content") or "").strip():
                continue
            conv.append({k: x[k] for k in ("role", "content", "reasoning_content", "tool_calls") if x.get(k)})
        if not conv or conv[-1]["role"] != "assistant":
            continue
        rid = str(r.get("uuid") or r.get("id") or f"{src.name}-{i}")
        first_user = next((x.get("content", "") for x in conv if x["role"] == "user"), "")
        yield Doc(id=rid, conv=conv, decon_text=first_user,
                  meta={k: r.get(k) for k in ("capability_target", "reasoning") if k in r})


# ------------------------------------------------------------------------------------------------ G5 RC

def tweet_qa(src: SourceSpec, files: list[str]) -> Iterator[RCItem]:
    """ucsbai/tweet_qa train: one tweet, one question, human answers (often a span; free otherwise)."""
    for r in iter_parquet(files):
        ans = (r.get("Answer") or [None])[0]
        if not ans or not r.get("Tweet"):
            continue
        kind = "span" if ans.lower() in r["Tweet"].lower() else "free"
        yield RCItem(id=f"tweetqa-{r['qid']}", context=r["Tweet"].strip(), qas=[QA(r["Question"].strip(), ans.strip(), kind)])


def qasper(src: SourceSpec, files: list[str]) -> Iterator[RCItem]:
    """allenai/qasper train (refs/convert/parquet): title + abstract + sections as the context (cut at
    options.max_context_chars at a paragraph boundary); per question the first annotator's answer: extractive spans
    (joined '; '), else yes / no, else the free-form answer; 'unanswerable' annotations -> None. A question whose
    evidence lies beyond the cut is dropped (its answer may be outside the kept text)."""
    max_chars = int(src.options.get("max_context_chars", 24000))
    for r in iter_parquet(files):
        parts = [r["title"].strip(), "Abstract\n" + r["abstract"].strip()]
        ft = r["full_text"]
        for name, paras in zip(ft["section_name"], ft["paragraphs"]):
            body = "\n".join(p.strip() for p in paras if p and p.strip())
            if body:
                parts.append(f"{(name or '').strip()}\n{body}".strip())
        ctx = ""
        for p in parts:
            if len(ctx) + len(p) + 2 > max_chars:
                break
            ctx = f"{ctx}\n\n{p}" if ctx else p
        qs = r["qas"]
        out = []
        for q, ans in zip(qs["question"], qs["answers"]):
            a = (ans.get("answer") or [None])[0]
            if not a:
                continue
            ev = [e for e in (a.get("evidence") or []) if e and not e.startswith("FLOAT SELECTED")]
            if a.get("unanswerable"):
                out.append(QA(q.strip(), None, "none"))
                continue
            if any(e.strip() not in ctx for e in ev):
                continue
            spans = [s for s in (a.get("extractive_spans") or []) if s.strip()]
            if spans:
                out.append(QA(q.strip(), "; ".join(s.strip() for s in spans), "span"))
            elif a.get("yes_no") is not None:
                out.append(QA(q.strip(), "Yes" if a["yes_no"] else "No", "yes_no"))
            elif (a.get("free_form_answer") or "").strip():
                out.append(QA(q.strip(), a["free_form_answer"].strip(), "free"))
        if out:
            yield RCItem(id=f"qasper-{r['id']}", context=ctx, qas=out, title="")


def cuad(src: SourceSpec, files: list[str]) -> Iterator[RCItem]:
    """theatticusproject/cuad-qa train (refs/convert/parquet): per contract options.windows windows of
    options.window_chars characters (starting at a line break); per window the clause questions whose every
    answer span lies inside it (answer = the spans joined '; ') and the questions with NO answer anywhere in the
    contract (genuinely unanswerable). Questions with an answer outside the window are left out."""
    o = src.options
    wchars, nwin = int(o.get("window_chars", 10000)), int(o.get("windows", 3))
    by_ctx: dict[str, list[dict]] = {}
    ctx_of: dict[str, str] = {}
    for r in iter_parquet(files):
        k = r["title"]
        by_ctx.setdefault(k, []).append(r)
        ctx_of[k] = r["context"]
    for k, rows in by_ctx.items():
        ctx = ctx_of[k]
        rng = random.Random(stable_hash("cuad", k))
        starts = sorted({0} | {rng.randrange(0, max(1, len(ctx) - wchars)) for _ in range(nwin - 1)})
        for w, s in enumerate(starts[:nwin]):
            if s:
                nl = ctx.find("\n", s)
                s = nl + 1 if 0 <= nl < s + 500 else s
            e = min(len(ctx), s + wchars)
            if e < len(ctx):
                nl = ctx.rfind("\n", s, e)
                e = nl if nl > s + wchars // 2 else e
            qas = []
            for r in rows:
                q = _cuad_question(r["question"])
                a = r["answers"]
                if not a["text"]:
                    qas.append(QA(q, None, "none"))
                elif all(s <= st and st + len(t) <= e for t, st in zip(a["text"], a["answer_start"])):
                    uniq = list(dict.fromkeys(t.strip() for t in a["text"]))
                    qas.append(QA(q, "; ".join(uniq), "span"))
            if qas:
                yield RCItem(id=f"cuad-{stable_hash(k):x}-{w}", context=ctx[s:e].strip(), qas=qas)


def _cuad_question(q: str) -> str:
    """'Highlight the parts (if any) of this contract related to "Governing Law" that should be reviewed by a
    lawyer. Details: Which state/country's law governs ...?' -> the Details question when present."""
    m = re.search(r"Details:\s*(.+)$", q.strip(), re.S)
    return m.group(1).strip() if m else q.strip()


def tydiqa_primary(src: SourceSpec, files: list[str]) -> Iterator[RCItem]:
    """google-research-datasets/tydiqa primary_task/train: context = the annotated passage (byte offsets into
    document_plaintext); answer = the minimal answer span, or Yes / No; annotators found NO passage -> a random
    passage candidate of the article as the context and the question is genuinely unanswerable. A passage with
    no minimal answer and no yes/no is left out (passage-level answers are not spans). options.languages filters."""
    langs = set(src.options.get("languages", []))
    for i, r in enumerate(iter_parquet(files)):
        if langs and r["language"] not in langs:
            continue
        doc = r["document_plaintext"].encode("utf-8")
        cands = r["passage_answer_candidates"]
        ann = r["annotations"]
        pidx = ann["passage_answer_candidate_index"][0] if ann["passage_answer_candidate_index"] else -1
        key = f"tydi-{r['language']}-{stable_hash(r['document_url'], r['question_text']):x}"

        def passage(j):
            return doc[cands["plaintext_start_byte"][j]:cands["plaintext_end_byte"][j]].decode("utf-8", "ignore").strip()

        q = r["question_text"].strip()
        if pidx is None or pidx < 0:
            if not cands["plaintext_start_byte"]:
                continue
            j = stable_hash(key, "neg") % len(cands["plaintext_start_byte"])
            ctx = passage(j)
            if len(ctx) < 200:
                continue
            yield RCItem(id=key, context=ctx, qas=[QA(q, None, "none")], title=r["document_title"], lang=r["language"])
            continue
        ctx = passage(pidx)
        s, e = ann["minimal_answers_start_byte"][0], ann["minimal_answers_end_byte"][0]
        yn = (ann["yes_no_answer"][0] or "NONE").upper()
        if s is not None and s >= 0 and e > s:
            ans = doc[s:e].decode("utf-8", "ignore").strip()
            if ans and ans in ctx:
                yield RCItem(id=key, context=ctx, qas=[QA(q, ans, "span")], title=r["document_title"], lang=r["language"])
        elif yn in ("YES", "NO"):
            yield RCItem(id=key, context=ctx, qas=[QA(q, yn.capitalize(), "yes_no")], title=r["document_title"],
                         lang=r["language"])


def rc_items(src: SourceSpec, files: list[str]) -> Iterator[RCItem]:
    """RC items jsonl ({id, context, lang, qas: [{question, answer | null}]}): span_qa_synth.py assemble."""
    for r in iter_jsonl(files):
        qas = [QA(q["question"], q.get("answer"), q.get("kind") or ("span" if q.get("answer") else "none"))
               for q in r["qas"]]
        yield RCItem(id=str(r["id"]), context=r["context"], qas=qas, title=r.get("title", ""), lang=r.get("lang", "en"))


ADAPTERS = {
    "gsm8k": gsm8k, "hendrycks_math": hendrycks_math, "aqua_rat": aqua_rat, "omr_cot": omr_cot,
    "chat_messages": chat_messages,
    "rc_items": rc_items, "tweet_qa": tweet_qa, "qasper": qasper, "cuad": cuad, "tydiqa_primary": tydiqa_primary,
}
