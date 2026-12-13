"""Identity: teacher paraphrases / translations of the identity templates with the placeholders KEPT.

Input: identity_v0 rows (scripts/posttrain/data/make_identity.py; datasets.md §4) whose answers carry
``{{MODEL_NAME}}``, ``{{CREATOR_NAME}}``, ``{{KNOWLEDGE_CUTOFF}}``. The name and cutoff are not decided, so the
output keeps the placeholders and is rendered later (``make_identity.py --render``, which substitutes them in
any row). Per input row and target language (the row's own language = a paraphrase; others = a translation of
the question and answer), the aux teacher returns JSON {"question", "answer"}.

Kept when: the answer has exactly the input answer's placeholders (none lost, none invented; the question has
none unless the input question had them), the answer is in the target language (LID + script whitelist, with
the placeholders removed), no model / lab name (convert's leak list), no digits that the input did not have (no
invented parameter counts / dates), and the answer is at most ``max_len_ratio`` x the input's length.
Multi-turn rows (an unrelated first exchange, then the identity question) are paraphrased in their own language
only. ``think_frac`` of the rows get a short templated English reasoning (identity in think mode too; a
teacher's reasoning would talk about the teacher's own identity).
"""

from __future__ import annotations

import random
import re
from collections import Counter
from typing import Mapping, Sequence

from ..convert import _LEAK
from ..schema import stable_hash
from .common import Usage, conv_row, lang_name, lang_problems, message, record, run_items

PLACEHOLDER = re.compile(r"\{\{[A-Z_]+\}\}")

PROMPT = """Rewrite the following exchange between a user and an AI assistant {how}.

Rules:
- Keep every placeholder in double curly braces (like {{{{MODEL_NAME}}}}) EXACTLY as written, unchanged and untranslated, and keep each one in the answer.
- Keep the meaning and every fact of the answer; do not add new facts, numbers, dates, names or capabilities.
- Vary the wording naturally (do not translate word by word); the user question may be phrased differently but must ask the same thing.
- Return one JSON object and nothing else: {{"question": "...", "answer": "..."}}

USER: {question}
ASSISTANT: {answer}"""

REASONING = [
    "The user is asking about my identity. I'm {{MODEL_NAME}}, built by the {{CREATOR_NAME}} consortium. "
    "I'll answer briefly in {lang}.",
    "This is a question about who I am. I should say I'm {{MODEL_NAME}} from the {{CREATOR_NAME}} consortium "
    "and keep it short. The user wrote in {lang}, so I'll answer in {lang}.",
    "The user wants to know about me. I'll state the facts I know about myself, without inventing details, "
    "and reply in {lang}.",
]


def placeholders(text: str) -> Counter:
    return Counter(PLACEHOLDER.findall(text or ""))


def check_paraphrase(src_q: str, src_a: str, q: str, a: str, lang: str, max_len_ratio: float = 2.0) -> list[str]:
    p = []
    if not q or not a:
        return ["empty"]
    if set(placeholders(a)) != set(placeholders(src_a)):
        p.append("placeholders_answer")
    if set(placeholders(q)) - set(placeholders(src_q)):
        p.append("placeholders_question")
    plain_a = PLACEHOLDER.sub("X", a)
    plain_q = PLACEHOLDER.sub("X", q)
    if _LEAK.search(plain_a) or _LEAK.search(plain_q):
        p.append("model_name")
    if set(re.findall(r"\d+", plain_a)) - set(re.findall(r"\d+", PLACEHOLDER.sub("X", src_a))):
        p.append("new_digits")
    if len(a) > max_len_ratio * max(len(src_a), 80):
        p.append("too_long")
    p += lang_problems(plain_a, lang)
    p += [f"q_{x}" for x in lang_problems(plain_q, lang) if x.startswith("lang")]
    return p


async def run(teacher, aux, items: Sequence[Mapping], n: int | None = None, seed: int = 0, skip: set = frozenset(),
              concurrency: int = 8, on_record=None, langs: Sequence[str] = ("en", "de", "fr", "es", "it", "nl", "pl",
                                                                            "pt", "sv", "da", "fi", "cs", "ro",
                                                                            "hu", "el", "bg"),
              per_row: int = 1, think_frac: float = 0.3, max_len_ratio: float = 2.0, **_) -> list[dict]:
    """Per input row ``per_row`` target languages (the row's own language first for multi-turn rows)."""
    jobs = []
    for it in items:
        msgs = it.get("messages") or []
        if len(msgs) < 2 or msgs[-1]["role"] != "assistant" or msgs[-2]["role"] != "user":
            continue
        if any(m["role"] == "system" for m in msgs):      # operator-persona rows stay as they are
            continue
        src_lang = it.get("language") or "en"
        rng = random.Random(stable_hash(seed, it["id"], "identity"))
        targets = [src_lang] if len(msgs) > 2 else rng.sample(list(langs), min(per_row, len(langs)))
        for lang in targets:
            jobs.append({"id": f"{it['id']}@{lang}", "src": it, "lang": lang, "src_lang": src_lang})
    random.Random(seed).shuffle(jobs)

    async def one(job):
        u = Usage()
        msgs = job["src"]["messages"]
        q0, a0 = msgs[-2]["content"], msgs[-1]["content"]
        how = (f"in {lang_name(job['lang'])} (paraphrase it)" if job["lang"] == job["src_lang"]
               else f"in {lang_name(job['lang'])} (translate it from {lang_name(job['src_lang'])})")
        val, rep = await aux.ask_json([{"role": "user", "content": PROMPT.format(how=how, question=q0, answer=a0)}],
                                      key=(job["id"],), usage=u, role="paraphraser", max_tokens=1200)
        if not isinstance(val, dict):
            return record("identity", job["id"], None, ["no_json"], u, lang=job["lang"])
        q, a = str(val.get("question") or "").strip(), str(val.get("answer") or "").strip()
        prob = check_paraphrase(q0, a0, q, a, job["lang"], max_len_ratio)
        rng = random.Random(stable_hash(seed, job["id"], "think"))
        reasoning = None
        if rng.random() < think_frac:
            tpl = rng.choice(REASONING)
            if set(placeholders(tpl)) <= set(placeholders(a)):
                reasoning = tpl.replace("{lang}", lang_name(job["lang"]))
        out = [dict(m) for m in msgs[:-2]] + [message("user", q), message("assistant", a, reasoning)]
        row = conv_row(f"{job['id']}#identity", "synth_identity", out, language=job["lang"],
                       template=True, needs_render=True, src_id=job["src"]["id"], teacher=aux.name,
                       thinking_level="medium" if reasoning else "no_think")
        return record("identity", job["id"], row, prob, u, lang=job["lang"], translated=job["lang"] != job["src_lang"])

    return await run_items(jobs, n, skip, concurrency, on_record, one)
