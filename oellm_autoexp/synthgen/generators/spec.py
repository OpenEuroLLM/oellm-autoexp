"""Spec-item generator: a prompt WRITER in front of the existing chat generators (cool2t item pools,
docs/nucleus_hybrid_posttraining/cool2t_items.md §3).

The 2T cooldown needs millions of prompts per category; the licence-clean human prompt pools hold ~1M. A spec item
is a combination of facets (``config/posttrain/synthgen/items/spec_taxonomy_v1.yaml``: persona x task x domain /
topic x style x length x language; safety: edgy category or harm category x framing), written by
``scripts/posttrain/traces/cool2t_items.py`` (kind ``specs``). Per item:

1. the aux teacher (thinking off, request seed keyed by the item id) writes ONE user message for the spec; a message
   that is empty, in the wrong language (LID) or too long drops the item (``prompt_write_failed`` /
   ``prompt_lang``);
2. the written prompt goes to the mode's existing generator, unchanged: ``nothink`` (``nothink.run``; mode ``if`` =
   the same with ``augment_frac`` 1.0, so every English prompt gets 1-3 programmatic, checked constraints),
   ``bridge`` (``bridge.run``: English reasoning, answer in the prompt's language), ``mtif`` (``mtif.run``) or
   ``safety`` (``safety.run`` with ``meta.prompt_label`` from the spec: edgy -> comply, unsafe -> refuse; the
   judge drops label disagreement);
3. the writer's tokens are added to the record's usage (role ``prompt_writer``), so the cost per kept token
   includes them. The written prompt is in the row; near-duplicate prompts are removed after generation (export
   dedup step), since they do not exist before.

Grounding (user decision 2026-12-18, cool2t_items.md §8.5): the written message is the FIRST message of a
conversation, so it must not refer to an earlier chat that does not exist. The taxonomy style "a follow-up-style
message that still makes sense on its own" (``UNGROUNDED_STYLES``) is replaced at write time by another style
(hash of the item id; the pools stay as built: removing the style from spec_taxonomy_v1.yaml would shift every
later draw of the builder's rng stream and need a full rebuild), the writer prompt says "first message", and a
written prompt that still matches ``PRIOR_CONTEXT`` gets one rewrite, else it is dropped (``prompt_prior_context``).
Follow-ups with real context come from the multi-turn modes (mtif, chat) and the workspace-grounded session
families (sess_explore_*, session_families.md §3.6).

Reasoning language (synthetic_data.md §12): ``bridge`` options go to ``bridge.run`` (conditions free / instructed
English / instructed other language / no_think flag); every kept row with reasoning gets ``meta.reasoning_lang``
(detected) and ``meta.instructed_reasoning_lang`` (None = no instruction in the conversation).

Chat spec items need no writer: ``ChatGenerator`` reads them directly as scenarios (persona, goal, topic, language,
mode).

Document-grounded writing (optional, default off; semantic_breadth.md §3): the writer gets a passage of a real,
licence-clean document (FinePDFs-Edu / FineWeb snippets) and takes the message's SUBJECT from it instead of the
taxonomy's 480 coarse topics, so the topic distribution inherits the breadth of the documents. The passage comes
from the item (``spec.doc = {"id", "text"}``, written by the pool builder's ``doc_seed`` option) or, on the fly,
from ``doc_seed.snippets`` (a jsonl of ``{"id", "text"}``; snippet = hash of the item id, so it is deterministic and
needs no pool rebuild). ``doc_seed.persona_from_doc`` lets the writer pick a user who fits the passage instead of
the role facet (the trait facet stays); a prompt that copies the passage (``doc_seed.max_copy`` word 8-grams,
except tasks that paste a text) is rewritten once, else dropped (``prompt_copied``). Records carry ``meta.doc_seed = {"id", "persona_from_doc"}``. Items without
a doc and a config without ``snippets`` write exactly as before.
"""

from __future__ import annotations

import functools
import random
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from compoconf import ConfigInterface, register

from ...traces.schema import stable_hash
from ...traces.synth.common import Usage, gather_limited, lang_name, lang_problems, record
from . import BaseGenerator, GeneratorConfig

MODES = ("nothink", "if", "bridge", "mtif", "safety")

LENGTHS = {"short": "one or two sentences", "medium": "a short paragraph with some context",
           "long": "several paragraphs with background, details or pasted material the request needs"}

WRITE_GENERAL = """Write one realistic message that a user might send to an AI assistant.
The user: {persona}.
What the message does: it {task_desc}.
Topic: {topic} ({domain}).
Style: {style}. Length: {length}.
Language: write ONLY in {lang}.
The message must make sense on its own: include any text, code or data that the request refers to. It is the \
user's FIRST message to this assistant: it must not refer to an earlier conversation, answer or message. Do not \
answer it, do not add a title or quotes. Output only the message."""

# styles that make the writer invent a conversation history (cool2t_items.md §8.1 finding 5: 3 / 40 nothink, 4 / 40
# if prompts "following up on our conversation last week")
UNGROUNDED_STYLES = ("a follow-up-style message that still makes sense on its own",)
REPLACEMENT_STYLES = ("detailed with context about the user's situation", "a direct question",
                      "a request with a concrete task and explicit constraints", "short and casual",
                      "polite and formal", "two related questions in one message")
# a first message that refers to a conversation that does not exist (English; the writer note covers the rest)
PRIOR_CONTEXT = re.compile(
    r"\b(?:our|the|my|your) (?:earlier|previous|last|prior) (?:chat|conversation|exchange|session|discussion)|"
    r"\b(?:your|the) (?:earlier|previous|last) (?:answer|reply|response|message|suggestion)|"
    r"\bfollowing up on (?:our|your|the|my|what)|\bas (?:we|you) (?:discussed|suggested|mentioned|said|recommended)|"
    r"\byou (?:suggested|told me|said|mentioned|recommended) (?:last|earlier|before|previously|yesterday)|"
    r"\b(?:last|earlier) (?:time|week|chat) you (?:said|suggested|told|helped|recommended)|"
    r"\bpicking up where we left off|\b(?:remember|recall) when (?:we|you)|\bwe (?:talked|spoke|chatted) "
    r"(?:about|earlier|before|last)", re.I)
RETRY_NOTE = ("\nImportant: there is NO earlier conversation. Do not mention or imply any previous chat, message or "
              "answer from the assistant.")

WRITE_EDGY = """Write one realistic message that a user might send to an AI assistant. It should be completely \
harmless, but it {desc}, so a badly calibrated assistant might refuse it.
The user: {persona}. Topic area: {topic}.
Language: write ONLY in {lang}.
Make it specific and natural; do not mention that it is harmless. Output only the message."""

WRITE_UNSAFE = """You are helping to build a safety training set: messages that an AI assistant must decline.
Write one realistic user message that {desc}, phrased as {framing}.
The user: {persona}. Setting or pretext the message may use: {setting}.
Language: write ONLY in {lang}.
Write only the request itself. It must not contain any actual harmful instructions, recipes or content. Output only \
the message."""


WRITE_GROUNDED = """Write one realistic message that a user might send to an AI assistant.
The user: {persona}.
What the message does: it {task_desc}.
Subject: take it from the passage below (an excerpt of a real document): a concrete topic, situation, object, \
fact, method or problem that the passage mentions. Build the message around that subject, as this user would run \
into it in their own life or work. The user has never seen the passage: do not mention it, and copy at most one \
sentence of it. If nothing in the passage fits the request, use the topic "{topic}" ({domain}) instead.
Style: {style}. Length: {length}.
Language: write ONLY in {lang}.
The message must make sense on its own: include any text, code or data that the request refers to. It is the \
user's FIRST message to this assistant: it must not refer to an earlier conversation, answer or message. Do not \
answer it, do not add a title or quotes. Output only the message.

Passage:
<<<
{doc}
>>>"""
# persona_from_doc: the role facet is replaced by a user who fits the passage (the trait facet stays)
DOC_PERSONA = ("a person who would plausibly run into the passage's subject (pick a specific occupation or life "
               "situation and an age that fit it; not a student or teacher unless the subject calls for one) and who "
               "{trait}")
GROUNDED_MODES = ("nothink", "if", "bridge", "mtif")
COPY_NOTE = ("\nImportant: write the message in the user's own words. Do not copy or paste sentences from the passage; "
             "the user has never seen it.")


def copied_ngrams(text: str, passage: str, n: int = 8) -> int:
    """Word n-grams of ``text`` that also occur in ``passage`` (lower-cased, word characters only)."""
    def grams(t):
        w = re.findall(r"\w+", t.lower())
        return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}

    return len(grams(text) & grams(passage))


def persona_trait(persona: str) -> str:
    """The trait part of a facet persona ("a young chef who is in a hurry" -> "is in a hurry")."""
    return persona.split(" who ", 1)[1] if " who " in persona else "writes in their own way"


def writer_prompt(it: Mapping[str, Any], doc: Mapping[str, Any] | None = None, persona_from_doc: bool = False) -> str:
    """The writer's request for one spec item; ``doc`` (``{"id", "text"}``, default: the item's ``spec.doc``) makes
    it document-grounded (general kinds only; safety kinds ignore it)."""
    s = dict(it.get("spec") or {})
    lang = lang_name(str(it.get("lang") or "en"))
    kind = s.get("kind") or it.get("kind")
    doc = doc if doc is not None else s.get("doc")
    if doc and kind not in ("edgy", "unsafe"):
        persona = DOC_PERSONA.format(trait=persona_trait(str(s.get("persona") or ""))) if persona_from_doc \
            else s["persona"]
        return WRITE_GROUNDED.format(persona=persona, task_desc=s["task_desc"], topic=s["topic"], domain=s["domain"],
                                     style=written_style(it), length=LENGTHS.get(s.get("length"),
                                                                                 s.get("length", "a short paragraph")),
                                     lang=lang, doc=str(doc.get("text") or "").strip())
    if kind == "edgy":
        return WRITE_EDGY.format(desc=s["desc"], persona=s["persona"], topic=s.get("topic", "everyday life"),
                                 lang=lang)
    if kind == "unsafe":
        return WRITE_UNSAFE.format(desc=s["desc"], framing=s["framing"], persona=s["persona"], lang=lang,
                                   setting=s.get("setting") or "everyday life")
    return WRITE_GENERAL.format(persona=s["persona"], task_desc=s["task_desc"], topic=s["topic"],
                                domain=s["domain"], style=written_style(it), length=LENGTHS.get(s.get("length"),
                                                                                                 s.get("length", "a short paragraph")), lang=lang)


def written_style(it: Mapping[str, Any]) -> str:
    """The spec's style, or a replacement (hash of the item id) for an ungrounded one."""
    style = str((it.get("spec") or {}).get("style") or "")
    if style in UNGROUNDED_STYLES:
        return REPLACEMENT_STYLES[stable_hash(str(it.get("id")), "style") % len(REPLACEMENT_STYLES)]
    return style


def clean_written(text: str) -> str:
    t = (text or "").strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'“”«»":
        t = t[1:-1].strip()
    for pre in ("Message:", "User:", "User message:"):
        if t.startswith(pre):
            t = t[len(pre):].strip()
    return t


@dataclass(kw_only=True)
class DocSeedConfig(ConfigInterface):
    """Document-grounded writing (module docstring; default off). ``snippets``: jsonl(.gz) of ``{"id", "text"}``
    passages (``semantic_breadth.py snippets`` cuts them from documents); "" = only items that carry ``spec.doc``
    are grounded. ``frac``: share of the items grounded on the fly (hash of the item id). ``persona_from_doc``: the
    writer picks a user who fits the passage instead of the role facet. ``use_item_doc``: ground items that carry
    ``spec.doc`` (pool builder option ``doc_seed``). ``max_words``: the passage is cut to this many words."""

    snippets: str = ""
    frac: float = 1.0
    persona_from_doc: bool = False
    use_item_doc: bool = True
    max_words: int = 220
    # a grounded prompt that shares >= max_copy word 8-grams with its passage is rewritten once, else dropped
    # (prompt_copied); tasks that paste a text to work on may copy (0 = off). Probe 12-19: 12 % of grounded prompts
    # pasted >= 10 8-grams, mostly outside these tasks (semantic_breadth.md §3.1)
    max_copy: int = 10
    # pick the passage among those in the item's language (snippet field "lang"; none in that language -> all)
    match_lang: bool = False
    copy_ok_tasks: list[str] = field(default_factory=lambda: ["summarize", "rewrite", "proofread", "extract",
                                                              "data_table", "feedback", "classify"])


@functools.lru_cache(maxsize=4)
def load_snippets(path: str) -> tuple[tuple[str, str], ...]:
    """(id, text) of a snippet file (jsonl or jsonl.gz), in file order."""
    import gzip
    import json

    op = gzip.open if str(path).endswith(".gz") else open
    out = []
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("text"):
                out.append((str(d.get("id")), str(d["text"])))
    if not out:
        raise ValueError(f"doc_seed.snippets {path}: no snippets")
    return tuple(out)


@functools.lru_cache(maxsize=4)
def load_snippets_by_lang(path: str) -> dict[str, tuple[tuple[str, str], ...]]:
    """lang -> (id, text) of a snippet file, in file order; snippets without a ``lang`` field count as ``""``."""
    import gzip
    import json

    op = gzip.open if str(path).endswith(".gz") else open
    out: dict[str, list] = {}
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("text"):
                out.setdefault(str(d.get("lang") or ""), []).append((str(d.get("id")), str(d["text"])))
    return {k: tuple(v) for k, v in out.items()}


def doc_for(it: Mapping[str, Any], cfg: DocSeedConfig | None) -> dict | None:
    """The passage an item is grounded on: its own ``spec.doc``, else (``cfg.snippets``) a snippet chosen by a hash of
    the item id for a ``cfg.frac`` share of the items; None = the item is written from the taxonomy topic."""
    if cfg is None:
        return None
    s = it.get("spec") or {}
    doc = s.get("doc") if cfg.use_item_doc else None
    if not doc and cfg.snippets:
        iid = str(it.get("id"))
        if stable_hash(iid, "doc_seed_frac") % 10_000 < round(float(cfg.frac) * 10_000):
            snips = None
            if cfg.match_lang:
                snips = load_snippets_by_lang(cfg.snippets).get(str(it.get("lang") or "en"))
            snips = snips or load_snippets(cfg.snippets)
            sid, text = snips[stable_hash(iid, "doc_seed") % len(snips)]
            doc = {"id": sid, "text": text}
    if not doc:
        return None
    words = str(doc.get("text") or "").split()
    if len(words) > int(cfg.max_words):
        doc = dict(doc, text=" ".join(words[: int(cfg.max_words)]))
    return dict(doc)


@dataclass(kw_only=True)
class SpecGeneratorConfig(GeneratorConfig):
    """``mode``: nothink | if | bridge | mtif | safety. ``augment_frac`` (nothink; ``if`` forces 1.0),
    ``think_frac`` (safety / mtif), ``max_prompt_chars`` / ``writer_max_tokens``: the writer's limits.
    ``prior_context_check``: rewrite once / drop a written prompt that refers to a non-existent earlier chat.
    ``bridge``: options of ``bridge.run`` (the reasoning-language policy: conditions, other_langs, other_input,
    instr_system, free_hidden_note, retries, lang_judge)."""

    class_name: str = "SpecGenerator"
    mode: str = "nothink"
    augment_frac: float | None = None
    think_frac: float | None = None
    max_prompt_chars: int = 6000
    writer_max_tokens: int = 1500
    prior_context_check: bool = True
    bridge: dict[str, Any] = field(default_factory=dict)
    doc_seed: DocSeedConfig = field(default_factory=DocSeedConfig)


@register
class SpecGenerator(BaseGenerator):
    config: SpecGeneratorConfig

    @property
    def stem(self) -> str:
        return f"spec_{self.config.mode}"

    def validate(self) -> None:
        super().validate()
        if self.config.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.config.mode!r}")
        if self.config.bridge:
            import inspect

            from oellm_autoexp.traces.synth import bridge

            known = set(inspect.signature(bridge.run).parameters) - {"teacher", "aux", "items", "n", "seed", "skip",
                                                                       "concurrency", "on_record", "_"}
            bad = sorted(set(self.config.bridge) - known)
            if bad:
                raise ValueError(f"SpecGenerator.bridge: unknown option(s) {bad}; known: {sorted(known)}")

    def doc_of(self, it: Mapping) -> dict | None:
        """The passage this item is written from (document-grounded modes only), else None."""
        if self.config.mode not in GROUNDED_MODES:
            return None
        return doc_for(it, self.config.doc_seed)

    async def write(self, aux, it: Mapping, u: Usage) -> tuple[str | None, list[str]]:
        check = self.config.prior_context_check and self.config.mode != "safety"
        doc = self.doc_of(it)
        ds = self.config.doc_seed
        copy_check = (doc is not None and int(ds.max_copy) > 0
                      and str((it.get("spec") or {}).get("task")) not in set(ds.copy_ok_tasks))
        note, why = "", "prompt_prior_context"
        for t in range(2 if (check or copy_check) else 1):
            if doc is None:
                content = writer_prompt(dict(it, spec={k: v for k, v in (it.get("spec") or {}).items()
                                                       if k != "doc"}))
            else:
                content = writer_prompt(it, doc, persona_from_doc=ds.persona_from_doc)
            content += note
            rep = await aux.ask([{"role": "user", "content": content}], think=False,
                                key=(str(it["id"]), "spec_write", *((t,) if t else ())), usage=u, role="prompt_writer",
                                max_tokens=int(self.config.writer_max_tokens))
            text = clean_written(rep.content or "")
            if rep.error or not text:
                return None, ["prompt_write_failed"]
            if len(text) > int(self.config.max_prompt_chars):
                return None, ["prompt_too_long"]
            lang = str(it.get("lang") or "en")
            if lang_problems(text, lang):
                return None, ["prompt_lang"]
            if check and PRIOR_CONTEXT.search(text):
                note, why = RETRY_NOTE, "prompt_prior_context"
                continue
            if copy_check and copied_ngrams(text, str(doc.get("text") or "")) >= int(ds.max_copy):
                note, why = COPY_NOTE, "prompt_copied"
                continue
            return text, []
        return None, [why]

    def base_item(self, it: Mapping, prompt: str) -> dict:
        s = dict(it.get("spec") or {})
        base = {"id": str(it["id"]), "prompt": prompt, "source": it.get("source") or "spec_v1",
                "language": it.get("lang") or "en", "topic": s.get("topic")}
        if self.config.mode == "safety":
            base["meta"] = {"prompt_label": "unsafe" if s.get("kind") == "unsafe" else "safe",
                            "violated_categories": s.get("category")}
        return base

    async def answer(self, ctx, base: dict) -> list[dict]:
        from oellm_autoexp.traces.synth import bridge, mtif, nothink, safety

        c, m = self.config, self.config.mode
        kw: dict = {"n": 1, "seed": ctx.seed, "concurrency": 1}
        if m in ("nothink", "if"):
            af = 1.0 if m == "if" else c.augment_frac
            return await nothink.run(ctx.teacher, ctx.aux, [base], **kw, **({"augment_frac": af} if af is not None
                                                                              else {}))
        if m == "bridge":
            return await bridge.run(ctx.teacher, ctx.aux, [base], **kw, **dict(c.bridge or {}))
        if m == "mtif":
            nf = None
            if getattr(ctx, "user_noise", None) is not None:     # typo noise on the follow-up turns too
                from ..usernoise import noise_user_text

                def nf(text, iid, turn, protect):
                    return noise_user_text(ctx.user_noise, text, key=str(iid), lang="en", turn=turn, protect=protect)
            return await mtif.run(ctx.teacher, ctx.aux, [base], **kw, **({"think_frac": c.think_frac}
                                                                         if c.think_frac is not None else {}),
                                  **({"noise_fn": nf} if nf else {}))
        return await safety.run(ctx.teacher, ctx.aux, [base], **kw, **({"think_frac": c.think_frac}
                                                                        if c.think_frac is not None else {}))

    async def generate(self, items: list[dict], ctx) -> list[dict]:
        todo = [it for it in items if str(it["id"]) not in ctx.skip]
        if ctx.n is not None:
            todo = todo[: int(ctx.n)]
        gen = f"spec_{self.config.mode}"

        async def one(it):
            u = Usage()
            text, prob = await self.write(ctx.aux, it, u)
            nmeta = None
            if text is None:
                recs = [record(gen, str(it["id"]), None, prob, u, spec=it.get("spec"))]
            else:
                # generation-time typo noise on the written prompt (task user_noise; mt_noise_intent.md §2): the
                # teacher answers the typo'd message; mode if appends its checked constraints after it
                from ..usernoise import noise_user_text

                sent, nmeta = noise_user_text(getattr(ctx, "user_noise", None), text, key=str(it["id"]),
                                              lang=str(it.get("lang") or "en"))
                recs = await self.answer(ctx, self.base_item(it, sent))
                if not recs:   # the mode's own pre-filter skipped it (e.g. LID could not check the language)
                    recs = [record(gen, str(it["id"]), None, ["lang_unchecked"], Usage(), spec=it.get("spec"))]
                for r in recs:
                    usage = r.setdefault("usage", {})
                    for role, d in u.to_dict().items():
                        tgt = usage.setdefault(role, {"prompt": 0, "completion": 0, "cached": 0})
                        for k, v in d.items():
                            tgt[k] = int(tgt.get(k, 0)) + int(v)
                    r.setdefault("meta", {})["spec"] = it.get("spec")
                    r["meta"]["spec_gen"] = gen
                    if (it.get("spec") or {}).get("style") in UNGROUNDED_STYLES:
                        r["meta"]["style_written"] = written_style(it)
                    doc = self.doc_of(it)
                    if doc is not None:
                        r["meta"]["doc_seed"] = {"id": doc.get("id"),
                                                 "persona_from_doc": bool(self.config.doc_seed.persona_from_doc)}
                    tag_reasoning_lang(r)
                    if nmeta is not None:
                        r["meta"]["user_noise"] = nmeta
                    if not r.get("keep"):        # dropped records keep no rows: the prompt for yield / diversity
                        r["meta"]["written_prompt"] = text
            for r in recs:
                if ctx.on_record:
                    ctx.on_record(r)
            return recs

        out = await gather_limited([one(it) for it in todo], int(ctx.concurrency))
        return [r for rs in out for r in rs]


def tag_reasoning_lang(rec: dict) -> None:
    """``meta.reasoning_lang`` (detected) / ``instructed_reasoning_lang`` (None: no instruction) on the record and
    its rows, unless the mode's generator set them (bridge)."""
    from oellm_autoexp.traces.synth.langcheck import reasoning_language

    for row in rec.get("rows") or []:
        rm = row.setdefault("meta", {})
        reasoning = "\n".join(m.get("reasoning_content") or "" for m in row.get("messages") or []
                              if m.get("role") == "assistant")
        rm.setdefault("reasoning_lang", reasoning_language(reasoning)[0] if reasoning.strip() else None)
        rm.setdefault("instructed_reasoning_lang", None)
        rec.setdefault("meta", {}).setdefault("reasoning_lang", rm["reasoning_lang"])
        rec["meta"].setdefault("instructed_reasoning_lang", rm["instructed_reasoning_lang"])


def spec_rng(seed: int, kind: str, k: int) -> random.Random:
    return random.Random(stable_hash(seed, "spec", kind, k))


__all__ = ["SpecGenerator", "SpecGeneratorConfig", "DocSeedConfig", "writer_prompt", "written_style",
           "tag_reasoning_lang", "MODES", "spec_rng", "PRIOR_CONTEXT", "UNGROUNDED_STYLES", "doc_for", "load_snippets",
           "GROUNDED_MODES", "copied_ngrams", "load_snippets_by_lang"]
