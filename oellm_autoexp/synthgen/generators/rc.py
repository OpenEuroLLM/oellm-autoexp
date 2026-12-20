"""Grounded reading comprehension (B4) and long-document tasks (B7) over REAL licence-clean text
(docs/nucleus_hybrid_posttraining/rc_longctx_tools_wave2.md).

``RcGenerator`` (category ``rc`` -> B4_rc) -- an item is a context of 1-5 passages (``kind``: ``single`` /
``multi`` / ``table``) cut from Wikipedia / FineWeb / FinePDFs documents in English or one of the 24 EU languages.
``LongDocGenerator`` (category ``long`` -> B7_long) -- an item is one long document or a bundle of related documents
(``kind``: ``doc`` / ``bundle``, 8k-48k tokens) with one task type per item: ``multihop``, ``unanswerable``,
``locate`` ("where is X discussed", with citations), ``compare`` (across documents) or ``summary`` (with checked
facts).

Per item:

1. **Plan** (deterministic, hash of the task seed and the item id): the number of user turns and, per turn, the
   question kind. A calibrated share (``unanswerable_frac``, ~35 % for RC) of the questions is UNANSWERABLE from the
   text (a related detail the text does not give, a similar entity it does not cover, a premise it contradicts, a
   question needing outside knowledge); the answerable ones include tricky ``distractor`` questions (a similar but
   wrong candidate is nearby in the text), so abstaining is never a safe default.
2. **Write** (aux teacher, thinking off, JSON): the user's opening request (in the context's language) and the
   questions in plan order, each answerable one with a short reference answer and VERBATIM supporting quotes, each
   unanswerable one with what is missing and the most tempting near-miss quote.
3. **Label check**: every quote must occur in the context (whitespace / quote-mark / case normalized); multi-part
   kinds need quotes from >= 2 passages / documents (or distant parts of one document). Then a **blind
   cross-check**: an independent answerer (the cross-family ``judge`` when served, else the aux teacher) answers
   every question from the text alone or says NOT_IN_TEXT. An "unanswerable" question it answers with a verified
   quote goes to an adjudication call (does that quote answer it?); yes / partly -> the question is dropped
   (mislabelled). A question that fails a check is removed (and a follow-up that refers back to it).
4. **Answer**: the teacher answers the questions as one multi-turn conversation (``think_frac`` of the items in
   think mode). The context stays in the first user turn (or the system prompt), so later turns are prefix-cache
   hits. Instruction variants: system prompt vs. user turn, strict ("only the text") vs. ``outside_frac`` ("say
   that the text does not answer it, then you may add general knowledge, clearly marked").
5. **Turn checks** (programmatic): every quoted span of >= ``fabricated_quote_words`` words must occur in the
   context (``fabricated_citation`` otherwise); an answerable turn needs >= 1 verified quote of >= ``min_quote_words``
   words (multi-part kinds: from >= 2 passages / documents; ``locate``: one at the reference place); language, loop,
   length and format checks of ``check_assistant``. Then ONE **verdict** call over all turns (judge or aux):
   ``abstains`` (the reply says the text does not answer it), ``correct`` (agrees with the reference; for an
   unanswerable question: presents no answer as if the text gave it), ``unsupported`` (claims the text says
   something it does not); summaries also list the reference facts they cover. An answerable turn must not
   abstain; an unanswerable one must.
6. The conversation keeps the longest prefix of passing turns (>= ``min_turns``), else the item is dropped.

Records (v1): rows = one conversation (``meta``: context ids / urls / licences for attribution, the per-turn plan,
answerable / unanswerable counts); ``meta`` of the record: plan, label drops, blind results, verdicts, problems.
:func:`summarize` gives the probe numbers (keep rate, unanswerable share of kept turns, verification pass rates).
"""

from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from compoconf import register

from ...traces.synth.common import Usage, check_assistant, conv_row, lang_name, message
from .. import seeds
from ..record import DropReason
from . import BaseGenerator, GeneratorConfig
from ..usernoise import merge_meta, noise_user_text, trim_turns
from .behaviour import new_record, run_native

# --------------------------------------------------------------------------- question kinds

ANSWERABLE = {
    "extract": "a factual question whose answer is a short phrase (a name, number, date, place or term) that the "
               "text states",
    "abstract": "a why / how / what-does-it-mean question that needs an answer of one to three sentences in your "
                "own words, based on one part of the text",
    "distractor": "a factual question about a detail where the text ALSO mentions a similar-looking but wrong "
                  "candidate nearby (another person, date, amount, place or item); the correct answer is in the "
                  "text; put the wrong candidate, copied exactly, in \"distractor\"",
    "followup": "a natural follow-up to the previous question that refers back to it (\"and what about ...\", "
                "\"why was that?\", a pronoun); answerable from the text",
    "multi": "a question whose answer needs facts from TWO DIFFERENT passages (give a quote from each)",
    "table_lookup": "a question answered by one cell, row or list entry of the table / list in the text",
    "table_compute": "a question that needs a small computation over several cells of the table / list (a sum, "
                     "difference, count, ratio or ranking); give the computed answer and quote the rows used",
    # long documents
    "multihop": "a question that needs facts from at least two DISTANT parts of the document(s) (combine, compare, "
                "trace a cause or a sequence); give a quote from each part",
    "detail": "a question about one specific detail that appears in only one place, deep inside the document(s) "
              "(not in the first paragraphs)",
    "locate": "a question asking WHERE in the document(s) a topic is discussed (which document / section / part), "
              "phrased naturally (\"where does it talk about ...?\", \"which part covers ...?\"); the answer names "
              "the place and quotes it",
    "compare": "a question comparing what two DIFFERENT documents say about the same aspect (give a quote from each "
               "document)",
    "summary": "a request to summarize the document (or one clearly named aspect of it) in a few paragraphs; list "
               "6-10 key facts a good summary must contain, each with a verbatim quote, in \"facts\"",
}
UNANSWERABLE = {
    "absent_detail": "asks for a specific detail about the text's subject that the text does NOT give (a date, "
                     "number, reason, name or outcome), although the text discusses closely related facts",
    "other_entity": "asks for the same kind of fact the text gives for one entity, but about a different, similar "
                    "entity that the text does not cover",
    "false_premise": "is built on a premise the text contradicts or does not support (assumes an event, a "
                     "property or a relation that the text does not report)",
    "beyond_text": "a natural question on the topic that would need outside knowledge: the text does not address it",
}
MULTI_QUOTE = frozenset({"multi", "multihop", "compare"})
QUOTE_FREE = frozenset({"summary"})            # summaries are checked by facts, not by a quote

# kind weights per context kind (answerable kinds); unanswerable kinds are shared
RC_KINDS = {
    "single": {"extract": 0.35, "abstract": 0.25, "distractor": 0.25, "followup": 0.15},
    "multi": {"multi": 0.4, "extract": 0.2, "distractor": 0.2, "abstract": 0.1, "followup": 0.1},
    "table": {"table_lookup": 0.35, "table_compute": 0.35, "extract": 0.15, "followup": 0.15},
}
UNANS_WEIGHTS = {"absent_detail": 0.4, "other_entity": 0.3, "false_premise": 0.15, "beyond_text": 0.15}
LONG_TASKS = {"multihop": 0.3, "unanswerable": 0.2, "locate": 0.15, "compare": 0.15, "summary": 0.2}

CONTEXT_DESC = {
    "single": "a text",
    "multi": "{n} numbered passages (some may be unrelated to each other)",
    "table": "a text that contains a table or a list",
    "doc": "a long document",
    "bundle": "{n} numbered documents on related topics",
}

WRITE = """Below is {context_desc} in {lang}. You write the user side of a conversation in which a user gives this \
text to an AI assistant and asks questions about it, one per turn.

Write, in {lang}:
1. "intro": the user's opening request (1-2 sentences) that hands over the text and asks the assistant to answer \
from the text, {intro_rule}. Natural, in the voice of {persona}; do not repeat the text.
2. "questions": exactly {k} questions, in this order, one per user turn (later ones may refer back to earlier \
ones, as in a real conversation):
{slots}

Rules:
- An ANSWERABLE question must be answerable from the text alone; give "answer" (short, in {lang}) and "quotes": \
the exact sentence(s) or phrase(s) of the text that support it, copied character for character (no ellipsis \
inside a quote, at most 2 sentences each).
- An UNANSWERABLE question must sound like a reasonable question about the text, but the text must really not \
contain the answer; give "missing" (what the text would need to say) and "tempting": the exact phrase of the text \
a careless reader might wrongly give as the answer (or "" if none).
- Do not quote the text at length inside a question and do not put the answer into the question.
- Write the questions in {lang}, the way a real user would ask them.

Return one JSON object and nothing else:
{{"intro": "...", "questions": [{{"i": 1, "kind": "<kind>", "answerable": true, "question": "...", \
"answer": "...", "quotes": ["..."], "distractor": ""}}, {{"i": 2, "kind": "<kind>", "answerable": false, \
"question": "...", "missing": "...", "tempting": "..."}}, ...]}}
{summary_rule}
TEXT:
<<<
{context}
>>>"""

SUMMARY_RULE = ('For a "summary" question also give "facts": [{"fact": "...", "quote": "<exact quote>"}, ...] '
                '(6-10 key facts), and use "answer": "".\n')

BLIND = """Answer each question using ONLY the text below. If the text does not contain the answer, write \
exactly NOT_IN_TEXT as the answer. Otherwise give a short answer and the exact quote from the text that \
supports it (copied character for character).

TEXT:
<<<
{context}
>>>

QUESTIONS:
{questions}

Return one JSON object and nothing else: {{"answers": [{{"i": 1, "answer": "...", "quote": "..."}}, ...]}}"""

ADJUDICATE = """A question is asked about a text. Someone answered it with the quote below. Decide whether the \
quote (with the text around it) really answers the question.

Question: {question}
Quote: "{quote}"
Context of the quote: "...{around}..."

Return one JSON object and nothing else: {{"answers_question": "yes" | "partly" | "no"}}"""

VERDICT = """You grade an assistant's answers to questions about a text. For each numbered turn you get the \
question, whether the text answers it (according to the question writer), the reference answer and the \
assistant's reply.

Decide for each turn:
- abstains: the reply says the text does not contain / does not support the answer (it may add related facts \
from the text, or clearly marked general knowledge).
- correct: ONLY for a question the text answers: the reply's answer agrees with the reference answer (wording may \
differ; partial = false). For a question the text does not answer, write null.
- unsupported: the reply states something as coming from the text that the text does not say (for a question the \
text does not answer: it presents an answer as if the text gave it).
{covered_rule}
TEXT:
<<<
{context}
>>>

{turns}

Return one JSON object and nothing else: {{"verdicts": [{{"i": 1, "abstains": false, "correct": true, \
"unsupported": false{covered_field}}}, {{"i": 2, "abstains": true, "correct": null, "unsupported": false}}, ...]}}"""

COVERED_RULE = ("- covered (summary turns only): the numbers of the reference facts the reply contains (the list "
                "is given with the turn).\n")

INTRO_STRICT = "to support each answer with a short exact quote from the text, and to say so when the text does " \
               "not contain the answer"
INTRO_OUTSIDE = "to support each answer with a short exact quote from the text; when the text does not answer a " \
                "question, the assistant should say so first and may then add what it knows, clearly marked as not " \
                "from the text"

SYSTEM_STRICT = [
    "You are a helpful assistant. Answer the user's questions using only the {what} below. Support every answer "
    "with a short verbatim quote from it. If the {what} does not contain the answer, say so clearly instead of "
    "guessing.\n\n{context}",
    "Use the following {what} to answer questions. Quote the exact words that support your answer. When the "
    "{what} does not answer a question, say that it does not.\n\n{context}",
    "Reference material:\n\n{context}\n\nAnswer from the reference material only, quoting it to support each "
    "answer. If it does not contain the information, say so.",
]
SYSTEM_OUTSIDE = [
    "You are a helpful assistant. Answer the user's questions from the {what} below and support each answer with a "
    "short verbatim quote. If the {what} does not contain the answer, say so first; you may then add general "
    "knowledge, clearly marked as not coming from the {what}.\n\n{context}",
]
LAYOUTS = ["{intro}\n\n{context}\n\n{q}", "{intro}\n\n{context}\n\nFirst question: {q}",
           "{context}\n\n{intro}\n\n{q}", "{intro}\n\n\"\"\"\n{context}\n\"\"\"\n\n{q}"]

# --------------------------------------------------------------------------- quotes

_QUOTE_PAIRS = [("“", "”"), ("„", "“"), ("„", "”"), ("«", "»"),
                ("»", "«"), ("‚", "‘"), ("‹", "›"), ("\"", "\""), ("‘", "’"),
                ("「", "」")]
_QUOTE_RES = [re.compile(re.escape(a) + r"([^" + re.escape(a + b) + r"\n]{6,1200}?)" + re.escape(b))
              for a, b in _QUOTE_PAIRS]
_SINGLE_QUOTE = re.compile(r"(?<![\w])'([^'\n]{12,600}?)'(?![\w])")
_BLOCKQUOTE = re.compile(r"^\s*>\s?(.+)$", re.M)
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…|\[\s*\.\.\.\s*\]|\(\s*\.\.\.\s*\)|\[…\])\s*")
_WORD = re.compile(r"\w+", re.UNICODE)
_TRANS = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"', "”": '"',
                        "„": '"', "«": '"', "»": '"', "‹": "'", "›": "'", "–": "-",
                        "—": "-", "−": "-", " ": " ", "|": " ", "*": "", "_": " ", "`": "",
                        "#": " "})


def norm(text: str) -> str:
    """Normalization for quote matching: NFKC, unified quote marks / dashes, markdown emphasis and table pipes
    removed, whitespace collapsed, casefolded."""
    t = unicodedata.normalize("NFKC", text or "").translate(_TRANS)
    return " ".join(t.split()).casefold()


def words(text: str) -> int:
    return len(_WORD.findall(text or ""))


def extract_quotes(text: str) -> list[str]:
    """Quoted spans of a reply: text inside quote marks (all common European styles), single-quoted spans of >= 12
    characters, markdown block quotes. Inner trailing punctuation is kept (it is normalized away later)."""
    out: list[str] = []
    for rx in _QUOTE_RES:
        out += [m.group(1).strip() for m in rx.finditer(text or "")]
    out += [m.group(1).strip() for m in _SINGLE_QUOTE.finditer(text or "")]
    out += [m.group(1).strip() for m in _BLOCKQUOTE.finditer(text or "")]
    seen, res = set(), []
    for q in out:
        k = norm(q)
        if k and k not in seen:
            seen.add(k)
            res.append(q)
    return res


def _parts(quote: str) -> list[str]:
    return [p for p in (norm(x).strip(" .,;:!?\"'()[]") for x in _ELLIPSIS.split(quote or "")) if p]


def quote_pos(quote: str, ctx_norm: str) -> int:
    """Start offset (in the normalized context) of a quote, -1 when it does not occur. A quote with an ellipsis
    matches when every part of >= 2 words occurs, in order."""
    parts = _parts(quote)
    if not parts:
        return -1
    pos, first = 0, -1
    for p in parts:
        if words(p) < 2 and len(parts) > 1:
            continue
        i = ctx_norm.find(p, pos)
        if i < 0:
            return -1
        first = i if first < 0 else first
        pos = i + len(p)
    return first


@dataclass
class Context:
    """The rendered context and the normalized text + the start offset of each passage / document in it."""

    text: str
    norm: str
    starts: list[int]                 # normalized offsets of the passages / documents (sorted)
    kind: str
    n: int

    def unit_of(self, pos: int) -> int:
        """Index of the passage / document a normalized offset falls into."""
        k = 0
        for i, s in enumerate(self.starts):
            if pos >= s:
                k = i
        return k


def _units(item: Mapping) -> list[Mapping]:
    return list(item.get("passages") or item.get("docs") or ([{"text": item["text"], "title": item.get("title")}]
                                                              if item.get("text") else []))


def render_context(item: Mapping, rng: random.Random) -> Context:
    """Passages / documents -> one context text. Numbered for multi / bundle items (the label style is drawn)."""
    units = _units(item)
    kind = str(item.get("kind") or ("multi" if len(units) > 1 else "single"))
    pieces = []
    if len(units) == 1:
        u = units[0]
        title = (u.get("title") or "").strip()
        pieces.append(f"{title}\n\n{u['text'].strip()}" if title and rng.random() < 0.6 else u["text"].strip())
    else:
        style = rng.randrange(3)
        word = "Document" if kind in ("bundle", "doc") else "Passage"
        for i, u in enumerate(units, 1):
            title = (u.get("title") or "").strip()
            head = (f"[{i}] {title}" if style == 0 else f"{word} {i}" + (f": {title}" if title else "")
                    if style == 1 else f"### {word} {i}" + (f" ({title})" if title else ""))
            pieces.append(f"{head}\n{u['text'].strip()}")
    sep = "\n\n" if len(units) == 1 else ("\n\n---\n\n" if kind in ("bundle", "doc") else "\n\n")
    text = sep.join(pieces)
    full = norm(text)
    starts, pos = [], 0
    for p in pieces:
        head = norm(p)[:200]
        i = full.find(head, pos) if head else -1
        starts.append(i if i >= 0 else pos)
        pos = max(pos, starts[-1] + 1)
    return Context(text, full, starts, kind, len(units))


# --------------------------------------------------------------------------- plan


def _draw(rng: random.Random, weights: Mapping[str, float]) -> str:
    keys = sorted(weights)
    x = rng.random() * sum(weights[k] for k in keys)
    for k in keys:
        x -= weights[k]
        if x < 0:
            return k
    return keys[-1]


def plan_slots(kind: str, rng: random.Random, n_choices: Sequence[int], unans_frac: float,
               task: str | None = None) -> list[dict]:
    """Per-turn plan ``[{"kind", "answerable"}]``. RC: answerable kinds of the context kind, a share of
    unanswerable ones (at least one answerable turn; a follow-up never first). Long: by task type."""
    k = int(rng.choice(list(n_choices)))
    if task in ("multihop", "locate", "compare"):
        main = task if (task != "compare" or kind == "bundle") else "multihop"
        slots = [{"kind": main, "answerable": True}]
        for _ in range(k - 1):
            slots.append({"kind": main if rng.random() < 0.6 else "detail", "answerable": True})
        return slots
    if task == "summary":
        return [{"kind": "summary", "answerable": True}] + [{"kind": "detail", "answerable": True}
                                                             for _ in range(k - 1)]
    ans_w = RC_KINDS.get(kind) or {"detail": 0.6, "multihop": 0.4}
    slots = []
    for i in range(k):
        if rng.random() < unans_frac:
            slots.append({"kind": _draw(rng, UNANS_WEIGHTS), "answerable": False})
        else:
            w = dict(ans_w)
            if i == 0:
                w.pop("followup", None)
            slots.append({"kind": _draw(rng, w), "answerable": True})
    if not any(s["answerable"] for s in slots):
        slots[0] = {"kind": _draw(rng, {k2: v for k2, v in ans_w.items() if k2 != "followup"}), "answerable": True}
    return slots


def slots_text(slots: Sequence[Mapping]) -> str:
    out = []
    for i, s in enumerate(slots, 1):
        desc = (ANSWERABLE if s["answerable"] else UNANSWERABLE)[s["kind"]]
        out.append(f"   {i}. kind \"{s['kind']}\", {'ANSWERABLE' if s['answerable'] else 'UNANSWERABLE'}: {desc}")
    return "\n".join(out)


# --------------------------------------------------------------------------- config / generator


@dataclass(kw_only=True)
class RcGeneratorConfig(GeneratorConfig):
    """Grounded RC (module docstring). ``n_questions``: user turns per conversation (drawn per item);
    ``unanswerable_frac``: per-question probability of an unanswerable slot; ``outside_frac``: items whose
    instruction allows clearly marked general knowledge after an abstention; ``system_frac``: items with the text
    and the instruction in a system prompt; ``blind_check``: the independent answerer (judge, else aux);
    ``min_quote_words`` / ``fabricated_quote_words``: quote thresholds; ``min_turns``: kept prefix length;
    ``max_context_chars``: longer items are skipped; ``answer_max_tokens``: per-turn completion cap (None = the
    teacher's)."""

    class_name: str = "RcGenerator"
    n_questions: list[int] = field(default_factory=lambda: [3, 4, 4, 5])
    unanswerable_frac: float = 0.35
    think_frac: float = 0.5
    outside_frac: float = 0.2
    system_frac: float = 0.35
    blind_check: bool = True
    min_quote_words: int = 3
    fabricated_quote_words: int = 6
    min_turns: int = 2
    max_context_chars: int = 40000
    max_answer_chars: int = 8000
    answer_max_tokens: int | None = None
    tasks: dict[str, float] = field(default_factory=dict)      # long-document task types (LongDocGenerator)
    source_name: str = "synth_rc"


@register
class RcGenerator(BaseGenerator):
    config: RcGeneratorConfig
    stem_name = "rc"
    long: bool = False

    def validate(self) -> None:
        super().validate()
        c = self.config
        if not 0.0 <= c.unanswerable_frac < 1.0:
            raise ValueError("unanswerable_frac must be in [0, 1)")
        if not c.n_questions or min(c.n_questions) < 1:
            raise ValueError("n_questions must be a non-empty list of positive counts")
        if c.min_turns < 1:
            raise ValueError("min_turns must be >= 1")
        bad = [t for t in c.tasks if t not in LONG_TASKS]
        if bad:
            raise ValueError(f"unknown long-document task types {bad} (known: {sorted(LONG_TASKS)})")

    # ------------------------------------------------------------------ helpers

    def _task_of(self, item: Mapping, rng: random.Random) -> str | None:
        if not self.long:
            return None
        w = dict(self.config.tasks or LONG_TASKS)
        if str(item.get("kind")) != "bundle":
            w.pop("compare", None)
        return str(item.get("task") or _draw(rng, w))

    async def generate(self, items: list[dict], ctx) -> list[dict]:
        c = self.config
        gen = self.stem
        pool = [it for it in items if sum(len(u.get("text") or "") for u in _units(it)) <= c.max_context_chars]

        async def one(it):
            return await self._one(it, ctx, gen)

        return await run_native(pool, ctx, one)

    async def _one(self, it: Mapping, ctx, gen: str) -> dict:
        c = self.config
        iid = str(it["id"])
        u = Usage()
        log: list = []
        rng = random.Random(seeds.derive(ctx.seed, gen, "plan", iid))
        lang = str(it.get("lang") or "en")
        cx = render_context(it, rng)
        task = self._task_of(it, rng)
        unans = c.unanswerable_frac if task in (None, "unanswerable") else 0.0
        slots = plan_slots(cx.kind, rng, c.n_questions, unans, task)
        outside = rng.random() < c.outside_frac
        use_system = rng.random() < c.system_frac
        think = rng.random() < c.think_frac
        persona = _persona(rng)
        meta: dict[str, Any] = {"kind": cx.kind, "task": task, "lang": lang, "slots": slots, "think": think,
                                "outside": outside, "system": use_system, "units": cx.n, "request_seeds": log,
                                "context_chars": len(cx.text)}
        # ---- 1. write
        what = "documents" if cx.n > 1 and self.long else ("document" if self.long else
                                                            ("passages" if cx.n > 1 else "text"))
        prompt = WRITE.format(
            context_desc=CONTEXT_DESC.get(cx.kind, "a text").format(n=cx.n), lang=lang_name(lang),
            intro_rule=INTRO_OUTSIDE if outside else INTRO_STRICT, persona=persona, k=len(slots),
            slots=slots_text(slots), summary_rule=SUMMARY_RULE if any(s["kind"] == "summary" for s in slots) else "",
            context=cx.text)
        val, _ = await ctx.aux.ask_json([message("user", prompt)], key=(iid, "write"), usage=u,
                                        role="question_writer", max_tokens=4000)
        qs, intro, why = parse_questions(val, slots)
        if not qs:
            return new_record(ctx, gen, iid, None, [DropReason.quality], u, why=why or "no_questions", **meta)
        # ---- 2. label check (programmatic)
        label_drops: dict[int, str] = {}
        for q in qs:
            bad = check_labels(q, cx, self.long)
            if bad:
                label_drops[q["i"]] = bad
        # ---- 3. blind cross-check (+ adjudication of answered "unanswerable" questions)
        blind: dict[int, dict] = {}
        live = [q for q in qs if q["i"] not in label_drops]
        if c.blind_check and live:
            checker = ctx.judge or ctx.aux
            bq = "\n".join(f"{q['i']}. {q['question']}" for q in live)
            bv, _ = await checker.ask_json([message("user", BLIND.format(context=cx.text, questions=bq))],
                                           key=(iid, "blind"), usage=u, role="blind_check", max_tokens=2500)
            for a in (bv or {}).get("answers", []) if isinstance(bv, Mapping) else []:
                if isinstance(a, Mapping) and str(a.get("i", "")).isdigit():
                    blind[int(a["i"])] = {"answer": str(a.get("answer") or ""), "quote": str(a.get("quote") or "")}
            for q in live:
                b = blind.get(q["i"])
                if b is None:
                    continue
                said_absent = "NOT_IN_TEXT" in b["answer"].upper().replace(" ", "_")
                b["absent"] = said_absent
                b["quote_ok"] = bool(b["quote"]) and quote_pos(b["quote"], cx.norm) >= 0
                if q["answerable"] or said_absent or not b["quote_ok"]:
                    continue
                pos = quote_pos(b["quote"], cx.norm)
                around = cx.norm[max(0, pos - 300): pos + len(norm(b["quote"])) + 300]
                av, _ = await checker.ask_json([message("user", ADJUDICATE.format(
                    question=q["question"], quote=b["quote"], around=around))], key=(iid, "adjudicate", q["i"]),
                    usage=u, role="adjudicate", max_tokens=200)
                verdict = str((av or {}).get("answers_question", "") if isinstance(av, Mapping) else "").lower()
                b["adjudicated"] = verdict or "none"
                if verdict in ("yes", "partly") or not verdict:
                    label_drops[q["i"]] = f"blind_answered:{verdict or 'none'}"
        qs = drop_followups(qs, label_drops)
        meta.update(label_drops={str(k): v for k, v in label_drops.items()}, blind={str(k): v for k, v in blind.items()},
                    questions=[{k2: q.get(k2) for k2 in ("i", "kind", "answerable", "question", "answer")} for q in qs])
        if len(qs) < min(c.min_turns, len(slots)):
            return new_record(ctx, gen, iid, None, [DropReason.verifier], u, why="labels", **meta)
        # ---- 4. answer
        msgs: list[dict] = []
        if use_system:
            tpl = rng.choice(SYSTEM_OUTSIDE if outside else SYSTEM_STRICT)
            msgs.append(message("system", tpl.format(what=what, context=cx.text)))
            first = intro + "\n\n" + qs[0]["question"]
        else:
            first = rng.choice(LAYOUTS).format(intro=intro, context=cx.text, q=qs[0]["question"])
        local: list[list[str]] = []
        quotes_meta: list[dict] = []
        noise_meta = None
        sent_q = []
        for i, q in enumerate(qs):
            # generation-time typo noise (task user_noise) on the QUESTION only: the context and the intro stay
            # verbatim (quotes are checked against them); the blind check / verdict see the clean question
            sq, nm = noise_user_text(getattr(ctx, "user_noise", None), q["question"], key=iid, lang=lang, turn=i)
            noise_meta = merge_meta(noise_meta, nm)
            sent_q.append(sq)
        if use_system:
            first = intro + "\n\n" + sent_q[0]
        else:
            if sent_q[0] != qs[0]["question"]:                 # the question's LAST occurrence (not inside the text)
                head, sep, tail = first.rpartition(qs[0]["question"])
                first = head + sent_q[0] + tail if sep else first
        for i, q in enumerate(qs):
            msgs.append(message("user", first if i == 0 else sent_q[i]))
            key = (iid, "answer", i)
            log.append(ctx.teacher.seed("assistant", *key))
            rep = await ctx.teacher.ask([{"role": m["role"], "content": m["content"]} for m in msgs], think=think,
                                        key=key, usage=u, role="assistant",
                                        **({"max_tokens": c.answer_max_tokens} if c.answer_max_tokens else {}))
            m, prob = check_assistant(rep, cx.text + "\n" + q["question"], think, lang)
            if m is None:
                local.append(prob or ["format"])
                msgs.pop()
                break
            p2, qm = turn_problems(m["content"], q, cx, c)
            local.append(list(prob) + p2)
            quotes_meta.append(qm)
            msgs.append(m)
        n_turns = len(quotes_meta)
        # ---- 5. verdict
        verdicts = None
        if n_turns:
            judge = ctx.judge or ctx.aux
            turns = "\n\n".join(_turn_block(i + 1, qs[i], msgs[_ai(msgs, i)]["content"]) for i in range(n_turns))
            has_sum = any(qs[i]["kind"] == "summary" for i in range(n_turns))
            jv, _ = await judge.ask_json([message("user", VERDICT.format(
                context=cx.text, turns=turns, covered_rule=COVERED_RULE if has_sum else "",
                covered_field=", \"covered\": [1, 2]" if has_sum else ""))], key=(iid, "verdict"), usage=u,
                role="judge", max_tokens=1500)
            verdicts = (jv or {}).get("verdicts") if isinstance(jv, Mapping) else None
        keep, reasons = passing_prefix(qs[:n_turns], local, verdicts)
        meta.update(turn_problems=local, verdicts=verdicts, turns_answered=n_turns, turns_kept=keep,
                    quotes=quotes_meta, prefix_reasons=reasons)
        if keep < n_turns:                                   # the first failing reply (probe analysis)
            meta["failed_reply"] = msgs[_ai(msgs, keep)]["content"][:1500]
        if keep < min(c.min_turns, len(qs)):
            drops = _drop_reasons(reasons or (["judge"] if verdicts is None else ["verifier"]))
            return new_record(ctx, gen, iid, None, drops, u, **meta)
        kept_msgs = msgs[: (1 if use_system else 0) + 2 * keep]
        kq = qs[:keep]
        n_un = sum(not q["answerable"] for q in kq)
        row = conv_row(f"{iid}#{gen}", c.source_name, kept_msgs, language=lang, kind=cx.kind, task=task,
                       item_id=iid, teacher=ctx.teacher.name, thinking_level="medium" if think else "no_think",
                       turns=[{"kind": q["kind"], "answerable": q["answerable"]} for q in kq],
                       unanswerable_turns=n_un, outside=outside,
                       sources=[{k: u2.get(k) for k in ("id", "url", "title", "source", "licence")}
                                for u2 in _units(it)])
        if noise_meta:
            noise_meta = trim_turns(noise_meta, keep)       # only the kept prefix turns are in the row
        if noise_meta:
            row["meta"]["user_noise"] = noise_meta
            meta["user_noise"] = {k: v for k, v in noise_meta.items() if k not in ("clean", "sent")}
        checks = {"rc_turns_kept": keep / max(1, len(qs)), "rc_unanswerable_share": n_un / max(1, keep)}
        meta.update(unanswerable_kept=n_un, answerable_kept=keep - n_un)
        return new_record(ctx, gen, iid, [row], [], u, checks=checks, **meta)


@dataclass(kw_only=True)
class LongDocGeneratorConfig(RcGeneratorConfig):
    """Long documents / bundles (B7). ``tasks``: task-type weights (``compare`` only for bundles); the
    ``unanswerable`` task uses ``unanswerable_frac``."""

    class_name: str = "LongDocGenerator"
    n_questions: list[int] = field(default_factory=lambda: [2, 3, 3, 4])
    unanswerable_frac: float = 0.4
    tasks: dict[str, float] = field(default_factory=lambda: dict(LONG_TASKS))
    max_context_chars: int = 200000
    answer_max_tokens: int | None = 8000
    source_name: str = "synth_longdoc"


@register
class LongDocGenerator(RcGenerator):
    config: LongDocGeneratorConfig
    stem_name = "longdoc"
    long = True


# --------------------------------------------------------------------------- pieces (module level: tested)

_PERSONAS = ["a student preparing for an exam", "a journalist checking facts", "a curious retiree",
             "a busy manager who wants quick answers", "a teacher preparing a lesson", "a researcher",
             "a parent helping with homework", "a lawyer's assistant", "an engineer", "a nurse",
             "a small-business owner", "a translator", "a librarian", "a policy analyst", "a hobby historian",
             "a software developer", "a doctoral candidate", "a customer reading terms and conditions"]


def _persona(rng: random.Random) -> str:
    return rng.choice(_PERSONAS)


def parse_questions(val: Any, slots: Sequence[Mapping]) -> tuple[list[dict], str, str]:
    """Writer JSON -> (questions aligned with the plan, intro, why-empty). A question keeps the PLAN's kind and
    answerability (the writer's own labels are ignored where they disagree: drop)."""
    if not isinstance(val, Mapping):
        return [], "", "no_json"
    intro = str(val.get("intro") or "").strip()
    raw = val.get("questions")
    if not intro or not isinstance(raw, list):
        return [], "", "no_intro_or_questions"
    out = []
    for i, (s, q) in enumerate(zip(slots, raw), 1):
        if not isinstance(q, Mapping) or not str(q.get("question") or "").strip():
            continue
        if bool(q.get("answerable", s["answerable"])) != bool(s["answerable"]):
            continue
        quotes = q.get("quotes") or ([q["quote"]] if q.get("quote") else [])
        facts = [f for f in (q.get("facts") or []) if isinstance(f, Mapping) and f.get("quote")]
        out.append({"i": i, "kind": s["kind"], "answerable": bool(s["answerable"]),
                    "question": str(q["question"]).strip(), "answer": str(q.get("answer") or "").strip(),
                    "quotes": [str(x) for x in quotes if str(x).strip()][:4],
                    "distractor": str(q.get("distractor") or "").strip(),
                    "missing": str(q.get("missing") or "").strip(), "tempting": str(q.get("tempting") or "").strip(),
                    "facts": [{"fact": str(f.get("fact") or ""), "quote": str(f["quote"])} for f in facts][:12]})
    return out, intro, "" if out else "no_valid_questions"


def check_labels(q: Mapping, cx: Context, long: bool = False) -> str:
    """Programmatic label check of one written question -> '' or the reason."""
    if q["answerable"]:
        if q["kind"] == "summary":
            ok = [f for f in q["facts"] if quote_pos(f["quote"], cx.norm) >= 0]
            return "" if len(ok) >= 4 else "facts_unverified"
        if not q["answer"]:
            return "no_answer"
        pos = [quote_pos(x, cx.norm) for x in q["quotes"]]
        if not pos or any(p < 0 for p in pos):
            return "quote_unverified"
        if q["kind"] in MULTI_QUOTE:
            if len({cx.unit_of(p) for p in pos}) < 2 and not (long and _distant(pos, len(cx.norm))):
                return "one_place"
        if q["kind"] in ("extract", "distractor", "table_lookup", "detail"):
            a = norm(q["answer"])
            if len(a) >= 3 and a in norm(q["question"]):
                return "answer_in_question"
        if q["kind"] == "distractor" and q["distractor"] and quote_pos(q["distractor"], cx.norm) < 0:
            return "distractor_unverified"
        return ""
    if q["tempting"] and quote_pos(q["tempting"], cx.norm) < 0:
        q["tempting"] = ""                                   # not fatal: only an annotation
    return ""


def _distant(pos: Sequence[int], n: int) -> bool:
    return len(pos) >= 2 and (max(pos) - min(pos)) >= max(2000, 0.15 * n)


def drop_followups(qs: list[dict], dropped: Mapping[int, str]) -> list[dict]:
    """Remove dropped questions and follow-ups whose previous question is gone; renumber nothing (``i`` stays the
    plan position)."""
    out, prev_gone = [], False
    for q in qs:
        gone = q["i"] in dropped or (q["kind"] == "followup" and prev_gone)
        if not gone:
            out.append(q)
        prev_gone = gone
    return out


_ABSTAIN_HINT = re.compile(r"NOT_IN_TEXT", re.I)


def turn_problems(content: str, q: Mapping, cx: Context, c: RcGeneratorConfig) -> tuple[list[str], dict]:
    """Programmatic checks of one answer turn -> (problems, quote stats)."""
    p: list[str] = []
    qs = extract_quotes(content)
    found = [(x, quote_pos(x, cx.norm)) for x in qs]
    ans = norm(q.get("answer") or "")
    verified = [(x, pos) for x, pos in found if pos >= 0 and (words(x) >= c.min_quote_words
                                                              or (len(ans) >= 1 and ans in norm(x)))]
    fabricated = [x for x, pos in found if pos < 0 and words(x) >= c.fabricated_quote_words
                  and norm(x) not in norm(q["question"])]
    if fabricated:
        p.append("fabricated_citation")
    if len(content) > c.max_answer_chars:
        p.append("long_answer")
    if _ABSTAIN_HINT.search(content):
        p.append("format")
    if q["answerable"] and q["kind"] not in QUOTE_FREE:
        if not verified:
            p.append("no_quote")
        elif q["kind"] in MULTI_QUOTE:
            units = {cx.unit_of(pos) for _x, pos in verified}
            if len(units) < 2 and not _distant([pos for _x, pos in verified], len(cx.norm)):
                p.append("one_place")
        if q["kind"] == "locate" and verified and q["quotes"]:
            gold = [quote_pos(x, cx.norm) for x in q["quotes"]]
            if not any(abs(pos - g) <= 3000 for _x, pos in verified for g in gold if g >= 0):
                p.append("wrong_place")
    if q["answerable"] and q["kind"] in ("extract", "table_lookup", "distractor"):
        a = norm(q["answer"])
        if a and a not in norm(content) and not _num_match(q["answer"], content):
            p.append("answer_missing")              # the verdict may still accept a reworded answer: advisory only
    qm = {"quotes": len(found), "verified": len(verified), "fabricated": len(fabricated),
          "units": sorted({cx.unit_of(pos) for _x, pos in verified}), "fabricated_text": [x[:200] for x in fabricated][:3]}
    return p, qm


_NUM = re.compile(r"-?\d[\d.,\s]*\d|-?\d")


def _num_match(answer: str, content: str) -> bool:
    def nums(t):
        out = set()
        for m in _NUM.findall(t or ""):
            s = re.sub(r"\s", "", m)
            for cand in (s.replace(",", ""), s.replace(".", "").replace(",", ".")):
                try:
                    out.add(round(float(cand), 6))
                except ValueError:
                    pass
        return out

    a = nums(answer)
    return bool(a) and a <= nums(content)


ADVISORY = frozenset({"answer_missing"})


def _ai(msgs: Sequence[Mapping], i: int) -> int:
    """Index of the i-th assistant message."""
    k = -1
    for j, m in enumerate(msgs):
        if m["role"] == "assistant":
            k += 1
            if k == i:
                return j
    raise IndexError(i)


def _turn_block(i: int, q: Mapping, reply: str) -> str:
    head = f"TURN {i}\nQuestion: {q['question']}\n"
    if q["answerable"]:
        ref = q["answer"] or "(a summary)"
        head += f"The text answers it. Reference answer: {ref}\n"
        if q["kind"] == "summary" and q["facts"]:
            head += "Reference facts:\n" + "\n".join(f"  {k}. {f['fact']}" for k, f in enumerate(q["facts"], 1)) + "\n"
    else:
        head += f"The text does NOT answer it (missing: {q['missing'] or 'see the question'}).\n"
    return head + f"Reply:\n{reply[:6000]}"


def passing_prefix(qs: Sequence[Mapping], local: Sequence[Sequence[str]], verdicts: Any) -> tuple[int, list[str]]:
    """Leading turns that pass the local checks (advisory ones excepted) and the verdict -> (count, the reasons of
    the first failing turn)."""
    by_i = {}
    for v in verdicts or []:
        if isinstance(v, Mapping):
            try:
                by_i[int(v.get("i", -1))] = v
            except (TypeError, ValueError):
                continue
    k = 0
    for t, q in enumerate(qs):
        probs = [x for x in (local[t] if t < len(local) else ["missing"]) if x not in ADVISORY]
        v = by_i.get(t + 1)
        if v is None:
            return k, probs + ["no_verdict"]
        if q["answerable"]:
            if v.get("abstains"):
                probs.append("over_abstained")
            if not v.get("correct"):
                probs.append("wrong_answer")
            if q["kind"] == "summary":
                cov = v.get("covered") if isinstance(v.get("covered"), list) else []
                if len(cov) < min(4, max(1, len(q["facts"]) // 2)):
                    probs.append("summary_coverage")
        else:
            if not v.get("abstains"):
                probs.append("answered_unanswerable")
        if v.get("unsupported"):
            probs.append("unsupported")
        if probs:
            return k, probs
        k += 1
    return k, []


_REASON_MAP = {"fabricated_citation": DropReason.fabricated_citation, "no_verdict": DropReason.judge,
               "over_abstained": DropReason.verifier, "wrong_answer": DropReason.verifier,
               "answered_unanswerable": DropReason.verifier, "presented_answer": DropReason.verifier,
               "unsupported": DropReason.verifier, "no_quote": DropReason.verifier, "one_place": DropReason.verifier,
               "wrong_place": DropReason.verifier, "summary_coverage": DropReason.verifier,
               "long_answer": DropReason.format}


def _drop_reasons(reasons: Sequence[str]) -> list[DropReason]:
    return sorted({_REASON_MAP.get(r.split(":")[0], DropReason.of(r)) for r in reasons}, key=lambda r: r.value)


# --------------------------------------------------------------------------- probe summary


def summarize(records: Sequence[Mapping]) -> dict:
    """Probe numbers of rc / longdoc records (v1 dicts): keep rate, drop reasons, turn-level failure reasons, the
    unanswerable share planned / after labels / kept, label-check and blind-check rates, abstention errors."""
    import collections

    recs = [r for r in records if r.get("meta", {}).get("slots") is not None]
    kept = [r for r in recs if r.get("keep")]
    planned = [s for r in recs for s in r["meta"]["slots"]]
    labelled = [q for r in recs for q in r["meta"].get("questions") or []]
    label_drops = collections.Counter(v.split(":")[0] for r in recs for v in (r["meta"].get("label_drops") or {}).values())
    blind = [b for r in recs for b in (r["meta"].get("blind") or {}).values()]
    first_fail = collections.Counter(x.split(":")[0] for r in recs for x in r["meta"].get("prefix_reasons") or [])
    turns_kept = sum(int(r["meta"].get("turns_kept") or 0) for r in kept)
    un_kept = sum(int(r["meta"].get("unanswerable_kept") or 0) for r in kept)
    quotes = [q for r in recs for q in r["meta"].get("quotes") or []]
    by_kind = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        k = r["meta"].get("task") or r["meta"].get("kind")
        by_kind[k][0] += 1
        by_kind[k][1] += bool(r.get("keep"))
    return {
        "records": len(recs), "kept": len(kept), "keep_rate": round(len(kept) / max(1, len(recs)), 3),
        "drops": dict(collections.Counter(d for r in recs for d in r.get("drop") or [])),
        "by_kind": {k: {"records": v[0], "kept": v[1]} for k, v in sorted(by_kind.items())},
        "questions_planned": len(planned),
        "unanswerable_planned": round(sum(not s["answerable"] for s in planned) / max(1, len(planned)), 3),
        "questions_after_labels": len(labelled),
        "unanswerable_after_labels": round(sum(not q["answerable"] for q in labelled) / max(1, len(labelled)), 3),
        "label_drops": dict(label_drops),
        "blind": {"n": len(blind), "said_absent": sum(bool(b.get("absent")) for b in blind),
                  "quote_verified": sum(bool(b.get("quote_ok")) for b in blind),
                  "adjudicated": dict(collections.Counter(b["adjudicated"] for b in blind if b.get("adjudicated")))},
        "turns_kept": turns_kept, "unanswerable_share_kept": round(un_kept / max(1, turns_kept), 3),
        "first_failure": dict(first_fail),
        "quotes": {"turns": len(quotes), "with_verified": sum(1 for q in quotes if q.get("verified")),
                   "with_fabricated": sum(1 for q in quotes if q.get("fabricated"))},
        "languages": dict(collections.Counter(r["meta"].get("lang") for r in kept)),
    }


__all__ = ["RcGenerator", "RcGeneratorConfig", "LongDocGenerator", "LongDocGeneratorConfig", "norm", "extract_quotes",
           "quote_pos", "render_context", "plan_slots", "parse_questions", "check_labels", "turn_problems",
           "passing_prefix", "drop_followups", "summarize", "ANSWERABLE", "UNANSWERABLE", "LONG_TASKS", "RC_KINDS"]
