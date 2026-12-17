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

Chat spec items need no writer: ``ChatGenerator`` reads them directly as scenarios (persona, goal, topic, language,
mode).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Mapping

from compoconf import register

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
The message must make sense on its own: include any text, code or data that the request refers to. Do not answer \
it, do not add a title or quotes. Output only the message."""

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


def writer_prompt(it: Mapping[str, Any]) -> str:
    s = dict(it.get("spec") or {})
    lang = lang_name(str(it.get("lang") or "en"))
    kind = s.get("kind") or it.get("kind")
    if kind == "edgy":
        return WRITE_EDGY.format(desc=s["desc"], persona=s["persona"], topic=s.get("topic", "everyday life"),
                                 lang=lang)
    if kind == "unsafe":
        return WRITE_UNSAFE.format(desc=s["desc"], framing=s["framing"], persona=s["persona"], lang=lang,
                                   setting=s.get("setting") or "everyday life")
    return WRITE_GENERAL.format(persona=s["persona"], task_desc=s["task_desc"], topic=s["topic"],
                                domain=s["domain"], style=s["style"], length=LENGTHS.get(s.get("length"), s.get(
                                    "length", "a short paragraph")), lang=lang)


def clean_written(text: str) -> str:
    t = (text or "").strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'“”«»":
        t = t[1:-1].strip()
    for pre in ("Message:", "User:", "User message:"):
        if t.startswith(pre):
            t = t[len(pre):].strip()
    return t


@dataclass(kw_only=True)
class SpecGeneratorConfig(GeneratorConfig):
    """``mode``: nothink | if | bridge | mtif | safety. ``augment_frac`` (nothink; ``if`` forces 1.0),
    ``think_frac`` (safety / mtif), ``max_prompt_chars`` / ``writer_max_tokens``: the writer's limits."""

    class_name: str = "SpecGenerator"
    mode: str = "nothink"
    augment_frac: float | None = None
    think_frac: float | None = None
    max_prompt_chars: int = 6000
    writer_max_tokens: int = 1500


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

    async def write(self, aux, it: Mapping, u: Usage) -> tuple[str | None, list[str]]:
        rep = await aux.ask([{"role": "user", "content": writer_prompt(it)}], think=False,
                            key=(str(it["id"]), "spec_write"), usage=u, role="prompt_writer",
                            max_tokens=int(self.config.writer_max_tokens))
        text = clean_written(rep.content or "")
        if rep.error or not text:
            return None, ["prompt_write_failed"]
        if len(text) > int(self.config.max_prompt_chars):
            return None, ["prompt_too_long"]
        lang = str(it.get("lang") or "en")
        if lang_problems(text, lang):
            return None, ["prompt_lang"]
        return text, []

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
            return await bridge.run(ctx.teacher, ctx.aux, [base], **kw)
        if m == "mtif":
            return await mtif.run(ctx.teacher, ctx.aux, [base], **kw, **({"think_frac": c.think_frac}
                                                                         if c.think_frac is not None else {}))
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
            if text is None:
                recs = [record(gen, str(it["id"]), None, prob, u, spec=it.get("spec"))]
            else:
                recs = await self.answer(ctx, self.base_item(it, text))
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
                    if not r.get("keep"):        # dropped records keep no rows: the prompt for yield / diversity
                        r["meta"]["written_prompt"] = text
            for r in recs:
                if ctx.on_record:
                    ctx.on_record(r)
            return recs

        out = await gather_limited([one(it) for it in todo], int(ctx.concurrency))
        return [r for rs in out for r in rs]


def spec_rng(seed: int, kind: str, k: int) -> random.Random:
    return random.Random(stable_hash(seed, "spec", kind, k))


__all__ = ["SpecGenerator", "SpecGeneratorConfig", "writer_prompt", "MODES", "spec_rng"]
