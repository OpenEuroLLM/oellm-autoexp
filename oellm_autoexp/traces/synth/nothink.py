"""No-think chat: general, instruction-following and multilingual prompts answered with thinking OFF.

The chat pool is almost all think-mode (anneal_hub_actions.md §4: B2 / B5 0 % no-think); the hub keeps >= 6 %
no-think chat at all times. Prompts: human chat prompts (OASST2 / Aya first user turns: Apache-2.0, human),
IF prompts with checkers (Nemotron-RL IF, Tulu-style) and, for ``augment_frac`` of the general prompts,
programmatic constraints (problems.CONSTRAINT_MAKERS). The teacher answers with thinking off.

Kept when: the request succeeded and finished, convert.normalize_assistant accepts it (no model / lab name,
no stray specials), no loop / repeated sentences, the answer is in the prompt's language (LID + script
whitelist; prompts whose language the LID cannot check are skipped) and, for IF items, every constraint holds.
Rows carry no reasoning, so build_chat_mask_data.py renders the empty think block and flags them ``/no_think``
(50 % unflagged by default).
"""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from oellm_autoexp.rl.rewards.instruction import if_reward

from ..schema import PoolItem, stable_hash
from .common import Teacher, Usage, check_assistant, conv_row, message, prompt_lang, prompt_of, record, run_items
from .problems import augment_if


def if_constraints(item: Mapping) -> list | None:
    v = item.get("verifier") or {}
    return list(v["constraints"]) if v.get("type") == "ifeval" and v.get("constraints") else None


def prepare(items: Sequence[Mapping], augment_frac: float = 0.3, seed: int = 0) -> list[dict]:
    """Items -> {"id", "prompt", "constraints" | None, "lang"}; ``augment_frac`` of the constraint-free English
    prompts get 1-3 programmatic constraints."""
    out = []
    for it in items:
        p = prompt_of(it).strip()
        if not p or p == "REDACTED":
            continue
        cons = if_constraints(it)
        lang = prompt_lang(p)
        if cons is None and lang == "en" and random.Random(stable_hash(seed, it["id"])).random() < augment_frac:
            aug = augment_if([PoolItem(id=str(it["id"]), source=str(it.get("source", "")), domain="chat",
                                       prompt=p)], seed=seed)[0]
            p, cons = aug.prompt, aug.verifier["constraints"]
        out.append({"id": str(it["id"]), "prompt": p, "constraints": cons, "lang": lang,
                    "source": it.get("source")})
    return out


async def answer_nothink(teacher: Teacher, it: Mapping, u: Usage, gen: str = "nothink", source: str = "synth_nothink",
                         **meta) -> dict:
    if it["lang"] is None:
        return record(gen, it["id"], None, ["lang_unchecked"], u, src=it.get("source"))
    rep = await teacher.ask([{"role": "user", "content": it["prompt"]}], think=False, key=(it["id"], gen), usage=u)
    m, prob = check_assistant(rep, it["prompt"], False, it["lang"], it["prompt"])
    if m is not None and it.get("constraints"):
        if if_reward(m["content"], it["constraints"], "all") < 1.0:
            prob.append("if_failed")
    row = conv_row(f"{it['id']}#{gen}", source, [message("user", it["prompt"]), m], thinking_level="no_think",
                   language=it["lang"], constraints=it.get("constraints"), teacher=teacher.name,
                   src=it.get("source"), **meta) if m is not None else None
    return record(gen, it["id"], row, prob if m is not None else (prob or ["rejected"]), u, lang=it["lang"],
                  src=it.get("source"), has_constraints=bool(it.get("constraints")))


async def run(teacher: Teacher, aux: Teacher, items: Sequence[Mapping], n: int | None = None, seed: int = 0,
              skip: set = frozenset(), concurrency: int = 8, on_record=None, augment_frac: float = 0.3,
              **_) -> list[dict]:
    prepped = [p for p in prepare(items, augment_frac, seed) if p["lang"]]   # LID-checkable languages only

    async def one(it):
        return await answer_nothink(teacher, it, Usage())

    return await run_items(prepped, n, skip, concurrency, on_record, one)
