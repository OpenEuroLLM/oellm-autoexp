"""Bridge rows: EU-language prompt -> ENGLISH reasoning -> answer in the prompt's language.

The hub's biggest ``/think`` LangOK lever (posttraining_hub_review.md §2: EN-only reasoning data 10 % LangOK,
+6 % bridge rows 89 %). Prompts: human EU-language prompts from the items (Aya / OASST2 first turns, kept when
the LID confirms an EU language) and, with ``write_prompts``, teacher-written prompts per language x seed topic x
style (topics.py) for the languages the items lack.

The teacher answers with thinking on and a system note "think in English, answer in <language>"; the note is
NOT in the training row (the model must learn the switch from the prompt's language alone). Kept when:
reasoning is English (LID, no CJK / Cyrillic leak), the visible answer is in the prompt's language (LID + the
translate stage's script whitelist relative to the prompt), no loop, convert's checks pass. ``bridge_note``
(off by default, translate.py's open decision) would add "The user wrote in X, so I will answer in X." to the
reasoning.
"""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from ..schema import stable_hash
from .common import (EU_LANGS, Teacher, Usage, check_assistant, conv_row, lang_name, lang_problems, message,
                     note_leak_problems, prompt_lang, prompt_of, reasoning_lang_problems, record, run_items)
from .topics import STYLES, TOPICS

NOTE = ("The user writes in {lang}. Do all of your thinking in English. Then write your final answer entirely in "
        "{lang}, natural and fluent, as a native speaker would.")

WRITE_PROMPT = ("Write one realistic message that a user might send to an AI assistant. Language: {lang} (write "
                "ONLY in {lang}). Topic: {topic}. Style: {style}. The message must make sense on its own. Output "
                "only the message, without quotes or explanations.")


async def write_prompt(aux: Teacher, lang: str, k: int, seed: int, u: Usage) -> dict | None:
    rng = random.Random(stable_hash(seed, lang, k))
    topic, style = rng.choice(TOPICS), rng.choice(STYLES)
    rep = await aux.ask([{"role": "user", "content": WRITE_PROMPT.format(lang=lang_name(lang), topic=topic,
                                                                       style=style)}],
                        think=False, key=("bridge_prompt", lang, k, seed), usage=u, role="prompt_writer",
                        max_tokens=600)
    text = (rep.content or "").strip().strip('"').strip()
    if rep.error or not text or lang_problems(text, lang):
        return None
    return {"id": f"bridgep:{lang}:{seed}:{k}", "prompt": text, "lang": lang, "source": "teacher_written",
            "topic": topic, "style": style}


def eu_items(items: Sequence[Mapping], langs: Sequence[str] = EU_LANGS) -> list[dict]:
    out = []
    for it in items:
        p = prompt_of(it).strip()
        # 0.6: at 0.4 fastText put a Somali Aya prompt into Estonian (and the teacher answered in Estonian)
        lang = prompt_lang(p, allowed=langs, min_conf=0.6) if p else None
        if lang:
            out.append({"id": str(it["id"]), "prompt": p, "lang": lang, "source": it.get("source", "")})
    return out


async def answer_bridge(teacher: Teacher, it: Mapping, u: Usage, bridge_note: bool = False,
                        source: str = "synth_bridge") -> dict:
    lang = it["lang"]
    msgs = [{"role": "system", "content": NOTE.format(lang=lang_name(lang))}, {"role": "user", "content": it["prompt"]}]
    rep = await teacher.ask(msgs, think=True, key=(it["id"], "bridge"), usage=u)
    m, prob = check_assistant(rep, it["prompt"], True, lang, it["prompt"])
    if m is not None:
        prob += reasoning_lang_problems(m["reasoning_content"] or "", allow_cyrillic=lang == "bg")
        prob += note_leak_problems(m["reasoning_content"] or "")
        if bridge_note:
            m["reasoning_content"] = m["reasoning_content"].rstrip() + \
                f"\n\nThe user wrote in {lang_name(lang)}, so I will answer in {lang_name(lang)}."
    row = conv_row(f"{it['id']}#bridge", source, [message("user", it["prompt"]), m], language=lang,
                   format="bridge", teacher=teacher.name, src=it.get("source"),
                   topic=it.get("topic")) if m is not None else None
    return record("bridge", it["id"], row, prob if m is not None else (prob or ["rejected"]), u, lang=lang,
                  src=it.get("source"))


async def run(teacher: Teacher, aux: Teacher, items: Sequence[Mapping], n: int | None = None, seed: int = 0,
              skip: set = frozenset(), concurrency: int = 8, on_record=None, langs: Sequence[str] = EU_LANGS,
              write_prompts: int = 0, bridge_note: bool = False, **_) -> list[dict]:
    """``write_prompts`` > 0: that many teacher-written prompts per language (round-robin over ``langs``) on top
    of the EU items; ``n`` caps the total."""
    pool = eu_items(items, langs)
    if write_prompts:
        u0 = Usage()
        jobs = [(lang, k) for k in range(write_prompts) for lang in langs]
        from .common import gather_limited

        written = await gather_limited([write_prompt(aux, lang, k, seed, u0) for lang, k in jobs], concurrency)
        # the prompt writer's tokens are part of the cost: spread over the written prompts
        share = {r: {kk: v // max(1, len(jobs)) for kk, v in d.items()} for r, d in u0.to_dict().items()}
        for w in written:
            if w is not None:
                w["usage_share"] = share
        pool += [w for w in written if w is not None]
    rng = random.Random(seed)
    rng.shuffle(pool)

    async def one(it):
        u = Usage()
        for role, d in (it.get("usage_share") or {}).items():
            u.add(role, {"prompt_tokens": d["prompt"], "completion_tokens": d["completion"]})
        return await answer_bridge(teacher, it, u, bridge_note)

    return await run_items(pool, n, skip, concurrency, on_record, one)
