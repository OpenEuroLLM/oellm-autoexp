"""Reading-comprehension rendering (G5): RCItems (one context + its questions) -> documents, with the share of
unanswerable questions set to a target rate (default 22 %, the 20-25 % of extractive_qa_sft_sources.md §4).

Rate: per source, unanswerable questions are kept with probability k = r * A / ((1 - r) * U) (capped at 1; hash of
the question, deterministic), so a source with many genuine negatives (CUAD, TyDiQA) is brought down to r and a
source with few keeps all of them. Sources with none (TweetQA) stay at 0 % -- the synthetic generator
(span_qa_synth.py) makes negatives where a source has none.

Formats (hash-picked per document): plain-text templates (context, then "Question: / Answer:" pairs, as the recall
evaluations read) and a ``chatml_fraction`` of ChatML conversations (user 1 = instruction + context + question 1,
one question per later turn). The answer is the verbatim span where the source gives one; unanswerable questions
get one of ``unanswerable_answers`` (``unanswerable_answers_by_lang`` for items in another language). Loss spans (the answers) are recorded for the held-out shards' sidecars.
"""

from __future__ import annotations

from typing import Iterable, Iterator

from adapters import RCItem
from collect_lib import Doc, hash_frac, pick

UNANSWERABLE = [
    "Not answerable from the text.",
    "The text does not say.",
    "The text does not contain the answer to this question.",
    "This cannot be answered from the given text.",
]
PLAIN = [
    ("{title}{context}\n\n", "Question: {q}\nAnswer: ", "\n\n"),
    ("Passage:\n{context}\n\n", "Q: {q}\nA: ", "\n\n"),
    ("Read the text and answer the questions with the exact words of the text where possible. If the text does "
     "not contain the answer, say so.\n\nText:\n{context}\n\n", "Question: {q}\nAnswer: ", "\n\n"),
    ("{title}Background: {context}\n\n", "Question: {q}\nAnswer: ", "\n\n"),
]
CHAT_INSTR = [
    "Answer the question using only the text below. Quote the exact words of the text where possible. If the "
    "text does not contain the answer, say that it is not answerable from the text.\n\n{context}\n\nQuestion: {q}",
    "{context}\n\nBased only on the text above: {q}",
    "Here is a text:\n\n{context}\n\nUsing only this text, answer: {q} If the text does not say, tell me.",
]


def rate_filter(items: list[RCItem], rate: float, salt: str = "neg", langs: Iterable[str] | None = None
                ) -> tuple[list[RCItem], dict]:
    """Drop unanswerable questions (hash-sampled) so they make up ``rate`` of the questions; ``langs``: only
    items of these languages keep unanswerable questions (others lose them)."""
    langs = set(langs or [])
    ok = lambda it: not langs or it.lang in langs  # noqa: E731
    a = sum(1 for it in items for q in it.qas if q.answer is not None)
    u = sum(1 for it in items for q in it.qas if q.answer is None and ok(it))
    k = min(1.0, rate * a / ((1 - rate) * u)) if u and rate < 1 else (1.0 if u else 0.0)
    out = []
    for it in items:
        qas = [q for q in it.qas if q.answer is not None or (ok(it) and hash_frac(f"{it.id}|{q.question}", salt) < k)]
        if qas:
            out.append(RCItem(it.id, it.context, qas, it.title, it.lang))
    a2 = sum(1 for it in out for q in it.qas if q.answer is not None)
    u2 = sum(1 for it in out for q in it.qas if q.answer is None)
    st = {"answerable": a2, "unanswerable": u2, "unanswerable_rate": round(u2 / max(1, a2 + u2), 4),
          "natural_unanswerable": u, "keep_prob": round(k, 4)}
    return out, st


def render(items: Iterable[RCItem], opts: dict | None = None) -> Iterator[Doc]:
    o = dict(opts or {})
    per_doc = int(o.get("qas_per_doc", 4))
    chat_frac = float(o.get("chatml_fraction", 0.5))
    neg = list(o.get("unanswerable_answers", UNANSWERABLE))
    neg_lang = {k: list(v) for k, v in (o.get("unanswerable_answers_by_lang") or {}).items()}
    for it in items:
        for c in range(0, len(it.qas), per_doc):
            qas = it.qas[c:c + per_doc]
            key = f"{it.id}#{c // per_doc}"
            negs = neg_lang.get(it.lang, neg)
            ans = [q.answer if q.answer is not None else pick(negs, f"{key}|{q.question}", "neg") for q in qas]
            meta = {"lang": it.lang, "qas": len(qas), "unanswerable": sum(q.answer is None for q in qas)}
            decon = it.context + "\n" + "\n".join(q.question for q in qas)
            if hash_frac(key, "chat") < chat_frac:
                instr = pick(CHAT_INSTR, key, "ci")
                conv = [{"role": "user", "content": instr.format(context=it.context, q=qas[0].question)},
                        {"role": "assistant", "content": ans[0]}]
                for q, a in zip(qas[1:], ans[1:]):
                    conv += [{"role": "user", "content": q.question}, {"role": "assistant", "content": a}]
                yield Doc(id=key, conv=conv, decon_text=decon, meta={**meta, "format": "chatml"})
                continue
            head, qa_tpl, sep = pick(PLAIN, key, "plain")
            title = f"{it.title}\n\n" if it.title else ""
            text = head.format(title=title, context=it.context)
            spans = []
            for i, (q, a) in enumerate(zip(qas, ans)):
                text += ("" if i == 0 else sep) + qa_tpl.format(q=q.question)
                spans.append((len(text), len(text) + len(a)))
                text += a
            yield Doc(id=key, text=text, spans=spans, decon_text=decon, meta={**meta, "format": "plain"})

