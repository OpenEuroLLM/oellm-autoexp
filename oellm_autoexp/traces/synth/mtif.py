"""Multi-turn instruction following (Multi-IF style): 2-4 user turns, each adding a verifiable constraint; every
assistant turn must satisfy ALL constraints given so far (accumulated).

The hub's largest single lever (+15.7 pp Multi-IF T3 at 7 %) and its loop risk (Rep24 13.8 -> 27.3 %), so: share
capped at 1-2 % of the chat group, n-gram loop / repeated-sentence filter on every answer, and an answer that
copies the previous answer unchanged on a "revise" turn is dropped.

Turn 1: a base request (English chat prompts of the items) + one constraint (problems.CONSTRAINT_MAKERS, our
checkers in rl/rewards/instruction.py). Turn k > 1: either "revise" (rewrite the previous answer, add a
constraint) or "follow-up" (a new related request, earlier constraints still apply, add one). Constraint sets
avoid infeasible pairs (problems._CONFLICTS). Mode per conversation: think with probability ``think_frac``.
An assistant turn that fails is re-sampled up to ``retries`` times (new seed); a turn that still fails drops
the conversation.
"""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from oellm_autoexp.rl.rewards.instruction import check_constraints

from ..schema import stable_hash
from .common import Teacher, Usage, check_assistant, conv_row, message, prompt_lang, prompt_of, record, run_items
from .problems import _CONFLICTS, CONSTRAINT_MAKERS

REVISE = [
    "Please rewrite your previous answer. {c} Keep following all of my earlier instructions.",
    "Can you redo that? {c} Everything I asked for before still applies.",
    "Revise your last response: {c} Don't drop any of the earlier requirements.",
]
FOLLOW = [
    "Now give me a concrete example. {c} All of my earlier formatting instructions still apply.",
    "Can you expand on the most important point? {c} Keep following my earlier instructions too.",
    "Summarise the key idea for a complete beginner. {c} The earlier instructions still hold.",
    "What are common mistakes people make here? {c} Please keep all previous requirements.",
    "How would this look in a different situation? {c} My earlier instructions still apply.",
]


def pick_constraints(rng: random.Random, k: int) -> list[str]:
    names = sorted(CONSTRAINT_MAKERS)
    chosen: list[str] = []
    for name in rng.sample(names, len(names)):
        if len(chosen) >= k:
            break
        if any({name, c} <= s for c in chosen for s in _CONFLICTS):
            continue
        chosen.append(name)
    return chosen


def plan(item_id: str, base: str, seed: int = 0, turns: tuple[int, int] = (2, 4)) -> list[dict]:
    """[{"user": text, "constraints": accumulated specs, "kind"}] for one conversation."""
    rng = random.Random(stable_hash(seed, item_id, "mtif"))
    t = rng.randint(*turns)
    names = pick_constraints(rng, t)
    out, acc = [], []
    for i, name in enumerate(names):
        spec, text = CONSTRAINT_MAKERS[name](rng)
        acc = acc + [spec]
        if i == 0:
            user, kind = base.rstrip() + "\n\n" + text, "first"
        elif rng.random() < 0.5:
            user, kind = rng.choice(REVISE).format(c=text), "revise"
        else:
            user, kind = rng.choice(FOLLOW).format(c=text), "follow"
        out.append({"user": user, "constraints": list(acc), "kind": kind, "name": name, "ctext": text})
    return out


async def converse(teacher: Teacher, item_id: str, steps: Sequence[Mapping], think: bool, lang: str, u: Usage,
                   retries: int = 2, rejected: list | None = None) -> tuple[list[dict] | None, list[str], int]:
    """``rejected``: filled with the conversation up to the failing turn + its last failed answer (when the answer
    passed the conversion), the rejected row of a dropped record (revise_and_pairs.md §3)."""
    msgs: list[dict] = []
    for k, st in enumerate(steps):
        msgs.append(message("user", st["user"]))
        prompt_text = "\n".join(m["content"] for m in msgs if m["role"] == "user")
        last_prob: list[str] = []
        last_m = None
        for r in range(retries + 1):
            send = [{"role": m["role"], "content": m["content"]} for m in msgs]
            rep = await teacher.ask(send, think=think, key=(item_id, "mtif", k, r), usage=u)
            m, prob = check_assistant(rep, prompt_text, think, lang)
            if m is not None:
                ok = check_constraints(m["content"], st["constraints"])
                if not all(ok):
                    prob.append(f"if_failed:{st['constraints'][ok.index(False)]['type']}")
                prev = [x for x in msgs if x["role"] == "assistant"]
                if st["kind"] == "revise" and prev and prev[-1]["content"].strip() == m["content"].strip():
                    prob.append("unchanged_revision")
            if m is not None and not prob:
                msgs.append(m)
                break
            last_prob = prob or ["rejected"]
            last_m = m if m is not None else last_m
        else:
            if rejected is not None and last_m is not None:
                rejected.extend(msgs + [last_m])
            return None, [f"turn{k + 1}:{p.split(':')[0]}" for p in last_prob[:1]] + last_prob, k
    return msgs, [], len(steps)


async def run(teacher: Teacher, aux: Teacher, items: Sequence[Mapping], n: int | None = None, seed: int = 0,
              skip: set = frozenset(), concurrency: int = 8, on_record=None, turns: Sequence[int] = (2, 4),
              think_frac: float = 0.5, retries: int = 2, max_prompt_chars: int = 1500, noise_fn=None,
              **_) -> list[dict]:
    """``noise_fn(text, item_id, turn, protect) -> (text, meta | None)``: typo noise on the follow-up turns (turn >= 1;
    the constraint sentence protected), from synthgen's SpecGenerator when the task has user_noise; None = clean."""
    pool = []
    for it in items:
        p = prompt_of(it).strip()
        if p and len(p) <= max_prompt_chars and prompt_lang(p, allowed=("en",)) == "en" and \
                not (it.get("verifier") or {}).get("constraints"):
            pool.append({"id": str(it["id"]), "prompt": p, "source": it.get("source", "")})

    async def one(it):
        u = Usage()
        steps = plan(it["id"], it["prompt"], seed, tuple(turns))
        noise_meta = None
        if noise_fn is not None:
            for k, st in enumerate(steps[1:], 1):
                st["user"], m = noise_fn(st["user"], it["id"], k, [st["ctext"]])
                noise_meta = m if noise_meta is None else noise_meta if m is None else {**noise_meta, **{
                    "turns": noise_meta["turns"] + m["turns"], "clean": {**noise_meta["clean"], **m["clean"]},
                    "sent": {**noise_meta.get("sent", {}), **m.get("sent", {})}}}
        think = random.Random(stable_hash(seed, it["id"], "mode")).random() < think_frac
        rej: list = []
        msgs, prob, done = await converse(teacher, it["id"], steps, think, "en", u, retries, rejected=rej)
        row = None
        # ``constraint_specs``: the accumulated constraints of the row's LAST turn (the re-check of a revision)
        if msgs is not None:
            row = conv_row(f"{it['id']}#mtif", "synth_mtif", msgs, turns=len(steps),
                           constraints=[s["name"] for s in steps], kinds=[s["kind"] for s in steps],
                           constraint_specs=steps[-1]["constraints"], language="en",
                           thinking_level="medium" if think else "no_think", teacher=teacher.name,
                           src=it.get("source"))
        elif rej:       # the rejected row: the conversation up to the failing turn and its failed answer
            row = conv_row(f"{it['id']}#mtif", "synth_mtif", rej, turns=done + 1,
                           constraints=[s["name"] for s in steps[:done + 1]],
                           kinds=[s["kind"] for s in steps[:done + 1]], constraint_specs=steps[done]["constraints"],
                           language="en", thinking_level="medium" if think else "no_think", teacher=teacher.name,
                           src=it.get("source"))
        return record("mtif", it["id"], row, prob, u, turns=len(steps), turns_done=done, think=think,
                      constraints=[s["name"] for s in steps], **({"follow_up_noise": noise_meta} if noise_meta else {}))

    return await run_items(pool, n, skip, concurrency, on_record, one)
