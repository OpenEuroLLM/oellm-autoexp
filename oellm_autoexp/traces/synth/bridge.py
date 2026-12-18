"""Bridge rows: EU-language prompt -> reasoning -> answer in the prompt's language.

The hub's biggest ``/think`` LangOK lever (posttraining_hub_review.md §2: EN-only reasoning data 10 % LangOK,
+6 % bridge rows 89 %). Prompts: human EU-language prompts from the items (Aya / OASST2 first turns, kept when
the LID confirms an EU language), spec prompts (SpecGenerator mode bridge) and, with ``write_prompts``,
teacher-written prompts per language x seed topic x style (topics.py).

**Reasoning-language policy** (user decision 2026-12-18, synthetic_data.md §12): reasoning in the input language
is allowed by default; an explicit reasoning-language instruction in the conversation must be followed; the
visible answer is always in the input language. Each item draws one condition (hash of the item id and the seed,
shares ``conditions``):

* ``free``: no instruction in the row. The teacher gets the hidden "think in English" note on a
  ``free_hidden_note`` share (so English reasoning stays in the mix; the note is not in the row and must not leak),
  otherwise nothing. Reasoning in English OR the input language is kept (``meta.reasoning_lang`` records which); a
  third language (or a CJK / Cyrillic leak) is dropped.
* ``instr_en``: a visible instruction "think in English" (system turn, or appended to the user message on a
  ``1 - instr_system`` share). Reasoning must be English.
* ``instr_other``: a visible instruction to reason in language L = the input language (``other_input`` share,
  non-English prompts) or another language of ``other_langs``. Reasoning must be L. Default ``other_input`` 1.0:
  in the 12-18 probe DS-V4.1-Flash followed "reason in <third language>" 0 / 6 times (it reasoned in English or the
  input language), so third-language instructions are off unless a teacher can produce them.
* ``nothink_flag``: a reasoning-language instruction + "/no_think" as the system turn's last line (the mode flag
  of chat_template.apply_mode_flag, preset, so build_chat_mask_data keeps it): no reasoning, the answer in the
  input language -- the flag wins over the instruction.

Instructed think rows that miss the language can get ``retries`` more samples with a teacher-only reminder (not in
the row); default 0 (the probe: 1 of ~10 retries succeeded, not worth a second full answer). The answer language is checked for every row: LID + script whitelist, and for the languages fastText confuses
(hr / mt / no / sk and their neighbours) markers + an aux-teacher judge fallback (langcheck.py). The row (and the
record) meta: ``reasoning_condition``, ``reasoning_lang`` (detected; "und" = too short; None for no_think),
``instructed_reasoning_lang`` (None in free rows), ``instruction_placement``, ``hidden_note``, ``lang_check``.
``bridge_note`` (off by default) appends "The user wrote in X, so I will answer in X." to English reasoning.
"""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from ..schema import stable_hash
from . import langcheck
from .common import (EU_LANGS, Teacher, Usage, check_assistant, conv_row, lang_name, lang_problems, message,
                     note_leak_problems, prompt_lang, prompt_of, reasoning_lang_problems, record, run_items,
                     same_lang)
from .topics import STYLES, TOPICS

NOTE = ("The user writes in {lang}. Do all of your thinking in English. Then write your final answer entirely in "
        "{lang}, natural and fluent, as a native speaker would.")
REMINDER = "Important: write your entire reasoning (thinking) in {r}. The final answer stays in {a}."

WRITE_PROMPT = ("Write one realistic message that a user might send to an AI assistant. Language: {lang} (write "
                "ONLY in {lang}). Topic: {topic}. Style: {style}. The message must make sense on its own. Output "
                "only the message, without quotes or explanations.")

CONDITIONS = {"free": 0.5, "instr_en": 0.25, "instr_other": 0.2, "nothink_flag": 0.05}
# instructed OTHER reasoning languages (besides the input language): fastText separates these reliably;
# hr / mt / no / sk only as the input language (langcheck.py)
OTHER_LANGS = ("de", "fr", "es", "it", "pl", "nl", "pt", "sv", "cs", "ro", "hu", "fi", "el", "da")

SYSTEM_INSTR = (
    "Think in {r}.",
    "Always do your reasoning in {r}, whatever language the user writes in.",
    "Your internal reasoning must be written in {r}. Reply to the user in the language they use.",
    "Reasoning language: {r}. Answer language: the user's language.",
    "You are a helpful assistant. When you think a problem through, think in {r}; write the final answer in the "
    "user's language.",
    "Use {r} for your chain of thought. The reply itself should match the user's language.",
)
USER_INSTR = (
    "(Please think in {r}, but answer in {a}.)",
    "Reason in {r} before you answer. Answer in {a}.",
    "PS: do your thinking in {r}; the answer itself should be in {a}.",
    "[Reasoning in {r}, reply in {a}, please.]",
)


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


def item_lang(p: str, declared: str | None, langs: Sequence[str]) -> str | None:
    """The prompt's EU language: fastText at >= 0.6 (0.4 put a Somali Aya prompt into Estonian); for the languages
    fastText confuses (no / da, cs / sk, hr / sl / sh / bs, mt) the group match at >= 0.3 refined by markers
    (langcheck.refine) -- the 12-17 probe lost 5 / 48 hr / mt / no / sk prompts as unchecked at 0.6. A declared
    language (spec / written prompts, already LID-checked by the writer) is trusted when the markers are unsure."""
    from ..lid import detect

    lang = prompt_lang(p, allowed=langs, min_conf=0.6)
    if lang and lang not in langcheck.GROUP_LANGS:
        return lang if not declared or lang == declared else None
    got, conf, _ = detect(p)
    got = {"nb": "no", "nn": "no"}.get(got, got)
    want = declared or lang or got
    members = langcheck.GROUPS.get(want)
    if members is None and declared and got == declared and conf >= 0.3:
        return declared         # a declared (writer-checked) language at low confidence (Irish at 0.57)
    if members is None or want not in langs or conf < 0.3:
        return None
    same_group = (got == "mt" or conf < 0.5) if want == "mt" else \
        (got in langcheck.GROUPS and set(langcheck.GROUPS[got]) == set(members))
    if not same_group:
        return None
    r = langcheck.refine(p, want)
    if r is not None:
        return r if r in langs and (not declared or r == declared) else None
    if declared:
        return declared
    return got if got in langs and conf >= 0.6 else None


def eu_items(items: Sequence[Mapping], langs: Sequence[str] = EU_LANGS) -> list[dict]:
    out = []
    for it in items:
        p = prompt_of(it).strip()
        declared = it.get("lang") or it.get("language")
        lang = item_lang(p, str(declared) if declared else None, langs) if p else None
        if lang:
            out.append({"id": str(it["id"]), "prompt": p, "lang": lang, "source": it.get("source", "")})
    return out


def _draw(shares: Mapping[str, float], u: float) -> str:
    tot = sum(max(0.0, float(v)) for v in shares.values()) or 1.0
    acc = 0.0
    for k, v in shares.items():
        acc += max(0.0, float(v)) / tot
        if u < acc:
            return k
    return list(shares)[-1]


def plan_condition(item_id: str, lang: str, seed: int = 0, conditions: Mapping[str, float] | None = None,
                   other_langs: Sequence[str] = OTHER_LANGS, other_input: float = 1.0, instr_system: float = 0.7,
                   free_hidden_note: float = 0.5) -> dict:
    """The reasoning-language condition of one item (pure function of the arguments)."""
    rng = random.Random(stable_hash(seed, item_id, "bridge_cond"))
    cond = _draw(dict(conditions or CONDITIONS), rng.random())
    out = {"condition": cond, "instructed": None, "placement": None, "template": None, "hidden_note": False}
    if cond == "free":
        out["hidden_note"] = rng.random() < free_hidden_note
        return out
    if cond == "instr_en":
        out["instructed"] = "en"
    else:
        others = [x for x in other_langs if x != lang]
        if cond == "nothink_flag":
            out["instructed"] = "en" if rng.random() < 0.5 or not others else rng.choice(others)
        elif lang != "en" and (rng.random() < other_input or not others):
            out["instructed"] = lang
        else:
            out["instructed"] = rng.choice(others)
    sys_place = cond == "nothink_flag" or rng.random() < instr_system
    out["placement"] = "system" if sys_place else "user"
    out["template"] = rng.randrange(len(SYSTEM_INSTR if sys_place else USER_INSTR))
    return out


def build_messages(prompt: str, lang: str, plan: Mapping) -> tuple[list[dict], list[dict]]:
    """(row messages before the answer, teacher messages) for a planned condition."""
    r, a = lang_name(plan["instructed"] or "en"), lang_name(lang)
    if plan["condition"] == "free":
        row = [message("user", prompt)]
        teacher = ([{"role": "system", "content": NOTE.format(lang=a)}] if plan["hidden_note"] else []) + \
            [{"role": "user", "content": prompt}]
        return row, teacher
    if plan["placement"] == "system":
        sys = SYSTEM_INSTR[plan["template"]].format(r=r)
        if plan["condition"] == "nothink_flag":
            sys += "\n\n/no_think"
        row = [message("system", sys), message("user", prompt)]
    else:
        row = [message("user", prompt.rstrip() + "\n\n" + USER_INSTR[plan["template"]].format(r=r, a=a))]
    return row, [{"role": m["role"], "content": m["content"]} for m in row]


async def reasoning_check(reasoning: str, lang: str, plan: Mapping, judge=None, key: tuple = (), usage=None
                          ) -> tuple[list[str], str, str]:
    """(problems, detected reasoning language, method) under the planned condition."""
    want = plan["instructed"]
    cyr_ok = "bg" in (lang, want)
    leak = [p for p in reasoning_lang_problems(reasoning, allow_cyrillic=cyr_ok) if not p.startswith("reasoning_lang")]
    got, _conf = langcheck.reasoning_language(reasoning)
    if got == "und":
        return leak, "und", "short"
    if plan["condition"] == "instr_en" or (plan["condition"] == "instr_other" and want == "en"):
        return leak + ([] if got == "en" else [f"reasoning_lang:{got}"]), got, "lid"
    if plan["condition"] == "instr_other":
        v, det, how = await langcheck.check_lang(reasoning, want, judge, key=(*key, "reasoning"), usage=usage)
        if v == "ok":
            return leak, want, how
        return leak + ([f"reasoning_lang:{det}"] if v == "wrong" else ["reasoning_lang_unchecked"]), det, how
    # free: English or the input language
    if got == "en":
        return leak, "en", "lid"
    grp = langcheck.GROUPS.get(lang)
    if same_lang(got, lang) or (grp is not None and langcheck.GROUPS.get(got) == grp):
        v, det, how = await langcheck.check_lang(reasoning, lang, judge, key=(*key, "reasoning"), usage=usage)
        if v == "wrong":
            return leak + [f"reasoning_lang:{det}"], det, how
        return leak, lang, how if v == "ok" else "group"
    return leak + [f"reasoning_lang:{got}"], got, "lid"


async def answer_lang_check(text: str, lang: str, judge=None, key: tuple = (), usage=None) -> tuple[list[str], str]:
    """Member-level answer-language check for the confusable groups (the group-level check ran already)."""
    if lang not in langcheck.GROUP_LANGS:
        return [], "lid"
    v, det, how = await langcheck.check_lang(text, lang, judge, key=(*key, "answer"), usage=usage)
    if v == "wrong":
        return [f"lang:{det}"], how
    return [], how if v == "ok" else "group"


async def answer_bridge(teacher: Teacher, it: Mapping, u: Usage, bridge_note: bool = False,
                        source: str = "synth_bridge", judge: Teacher | None = None, seed: int = 0,
                        policy: Mapping | None = None, retries: int = 1) -> dict:
    lang = it["lang"]
    plan = plan_condition(str(it["id"]), lang, seed, **dict(policy or {}))
    row_msgs, tmsgs = build_messages(it["prompt"], lang, plan)
    think = plan["condition"] != "nothink_flag"
    prompt_text = row_msgs[-1]["content"]
    tries = 1 + (max(0, int(retries)) if plan["instructed"] and think else 0)
    m, prob, rl, how, used = None, ["rejected"], None, "", 0
    for t in range(tries):
        msgs = tmsgs
        if t > 0:      # teacher-only reminder (the row keeps the visible instruction only)
            rem = REMINDER.format(r=lang_name(plan["instructed"]), a=lang_name(lang))
            msgs = ([{**tmsgs[0], "content": tmsgs[0]["content"].replace("\n\n/no_think", "") + "\n\n" + rem}]
                    + tmsgs[1:]) if tmsgs[0]["role"] == "system" else [{"role": "system", "content": rem}] + tmsgs
        rep = await teacher.ask(msgs, think=think, key=(it["id"], "bridge", *((t,) if t else ())), usage=u)
        used = t + 1
        m, prob = check_assistant(rep, prompt_text, think, lang, it["prompt"])
        if m is None:
            break
        prob += (await answer_lang_check(m.get("content") or "", lang, judge, (it["id"], t), u))[0]
        rl, how = None, ""
        if think:
            rp, rl, how = await reasoning_check(m["reasoning_content"] or "", lang, plan, judge, (it["id"], t), u)
            prob += rp
            if plan["hidden_note"]:     # instructed rows: the instruction is visible, mentioning it is fine
                prob += note_leak_problems(m["reasoning_content"] or "")
        if not any(p.startswith("reasoning_lang") for p in prob):
            break
    if m is not None and think and bridge_note and rl == "en":
        m["reasoning_content"] = m["reasoning_content"].rstrip() + \
            f"\n\nThe user wrote in {lang_name(lang)}, so I will answer in {lang_name(lang)}."
    meta = {"reasoning_condition": plan["condition"], "reasoning_lang": rl if think else None,
            "instructed_reasoning_lang": plan["instructed"], "instruction_placement": plan["placement"],
            "hidden_note": plan["hidden_note"], "lang_check": how or None, "tries": used}
    row = conv_row(f"{it['id']}#bridge", source, row_msgs + [m], language=lang, format="bridge",
                   teacher=teacher.name, src=it.get("source"), topic=it.get("topic"),
                   thinking_level="medium" if think else "no_think", **meta) if m is not None else None
    return record("bridge", it["id"], row, prob if m is not None else (prob or ["rejected"]), u, lang=lang,
                  src=it.get("source"), **meta)


async def run(teacher: Teacher, aux: Teacher, items: Sequence[Mapping], n: int | None = None, seed: int = 0,
              skip: set = frozenset(), concurrency: int = 8, on_record=None, langs: Sequence[str] = EU_LANGS,
              write_prompts: int = 0, bridge_note: bool = False, conditions: Mapping[str, float] | None = None,
              other_langs: Sequence[str] | None = None, other_input: float = 1.0, instr_system: float = 0.7,
              free_hidden_note: float = 0.5, retries: int = 0, lang_judge: bool = True, **_) -> list[dict]:
    """``write_prompts`` > 0: that many teacher-written prompts per language (round-robin over ``langs``) on top
    of the EU items; ``n`` caps the total. ``conditions`` / ``other_langs`` / ``other_input`` / ``instr_system`` /
    ``free_hidden_note``: the reasoning-language policy (module doc); ``retries``: extra samples of an instructed
    row that missed the reasoning language; ``lang_judge``: the aux teacher resolves unsure hr / mt / no / sk."""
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
    policy = {"conditions": conditions, "other_langs": tuple(other_langs or OTHER_LANGS), "other_input": other_input,
              "instr_system": instr_system, "free_hidden_note": free_hidden_note}
    judge = aux if lang_judge else None

    async def one(it):
        u = Usage()
        for role, d in (it.get("usage_share") or {}).items():
            u.add(role, {"prompt_tokens": d["prompt"], "completion_tokens": d["completion"]})
        return await answer_bridge(teacher, it, u, bridge_note, judge=judge, seed=seed, policy=policy,
                                   retries=retries)

    return await run_items(pool, n, skip, concurrency, on_record, one)
