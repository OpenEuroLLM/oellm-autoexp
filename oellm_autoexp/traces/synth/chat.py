"""General multi-turn chat (advice, writing, explanation, coding help, planning, brainstorming) with diverse
personas, both modes.

A conversation = persona (topics.PERSONAS) x task kind (topics.CHAT_TASKS) x language (``en_frac`` English, the
rest EU languages) x mode (``think_frac`` think). The user is simulated by the aux teacher (thinking off) with
user_sim.UserSimulator (the user's side only: visible assistant replies, never reasoning); the assistant is the
teacher. 2-``max_user_turns`` user turns; the simulator may end with [DONE] after the second turn.

Kept when: at least ``min_user_turns`` user turns, every simulated user message passes
user_sim.user_message_problems (no role flip, no tool syntax, no repeats) and is in the conversation's language,
every assistant turn passes convert's checks + loop + language checks. A failed assistant turn is re-sampled
once; a failed user turn ends the conversation (kept if it is long enough already).
"""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from ..schema import stable_hash
from ..noise import noise_text
from ..user_sim import UserSimulator, user_message_problems
from .common import EU_LANGS, Usage, check_assistant, conv_row, lang_name, lang_problems, message, record, run_items
from .topics import CHAT_TASKS, PERSONAS


def scenario(k: int, seed: int, en_frac: float = 0.7, think_frac: float = 0.5,
             langs: Sequence[str] = EU_LANGS) -> dict:
    rng = random.Random(stable_hash(seed, "chat", k))
    task = sorted(CHAT_TASKS)[k % len(CHAT_TASKS)]
    lang = "en" if rng.random() < en_frac else rng.choice(list(langs))
    return {"id": f"chat:{seed}:{k}", "persona": rng.choice(PERSONAS), "task": task, "lang": lang,
            "think": rng.random() < think_frac}


async def run(teacher, aux, items: Sequence[Mapping] = (), n: int | None = 100, seed: int = 0,
              skip: set = frozenset(), concurrency: int = 8, on_record=None, min_user_turns: int = 2,
              max_user_turns: int = 4, en_frac: float = 0.7, think_frac: float = 0.5,
              noise: Mapping | None = None, user_noise: Mapping | None = None, **_) -> list[dict]:
    # spec items (cool2t_items.py kind ``specs``, chat): {"id", "persona", "goal" | "task", "lang", "think",
    # "topic"} are the scenarios; without items the scenarios come from the seed
    scen = ([{**it, "id": str(it["id"])} for it in items if str(it["id"]) not in skip][: n or None] if items else
            [scenario(k, seed, en_frac, think_frac) for k in range((n or 100) + len(skip))])

    async def one(sc):
        u = Usage()
        sim = UserSimulator(aux.client, sampling={"temperature": 0.9, "top_p": 0.95, "max_tokens": 1024,
                                                  "seed": aux.seed(sc["id"], "user")},
                            extra_body={**aux.extra_body, **aux.think_off})
        persona = f"{sc['persona']}. You write in {lang_name(sc['lang'])}."
        topic = f" The topic: {sc['topic']}." if sc.get("topic") else ""
        goal = (f"You {sc.get('goal') or CHAT_TASKS[sc['task']]}.{topic} Pick a concrete, realistic situation that "
                f"fits who you are, and ask follow-up questions or for changes based on the assistant's answers.")
        system = sim.system(persona, goal)
        msgs: list[dict] = []
        users: list[str] = []
        probs: list[str] = []
        # typo noise on the simulated user turns: unified usernoise (task user_noise) when set, else the legacy
        # noise.py block from synth_v0.yaml (one gate per conversation, one seed per turn)
        un = dict(user_noise or {})
        if un:
            un.setdefault("enabled", True)
        noise_cfg = {} if un else dict(noise or {})
        noisy = (not un) and bool(noise_cfg) and random.Random(stable_hash(seed, sc["id"], "noise")).random() < float(
            noise_cfg.get("share", 0.3))
        noise_kinds: list[str] = []
        user_noise_meta: dict | None = None
        for t in range(max_user_turns):
            ut = await sim.next_message(system, msgs)
            u.add("user_sim", ut.usage)
            if ut.done and t >= min_user_turns:
                break
            p = user_message_problems(ut.text, users) + (lang_problems(ut.text, sc["lang"], check_script=False)
                                                         if ut.text else [])
            if p or ut.done:
                probs += [f"user{t + 1}:{x.split(':')[0]}" for x in (p or ["early_done"])]
                break
            text = ut.text
            turn_noise = None
            if un:
                from oellm_autoexp.synthgen.usernoise import merge_meta, noise_user_text

                new_text, nm = noise_user_text(un, text, key=sc["id"], lang=sc.get("lang") or "en", turn=t)
                if nm is not None:
                    text = new_text
                    turn_noise = nm
            elif noisy:
                text, applied = noise_text(text, rate=float(noise_cfg.get("rate", 0.03)),
                                           rng=random.Random(stable_hash(seed, sc["id"], t, "typo")))
                noise_kinds.extend(applied)
            users.append(text)
            msgs.append(message("user", text))
            m = None
            for r in range(2):
                rep = await teacher.ask([{"role": x["role"], "content": x["content"]} for x in msgs], think=sc["think"],
                                        key=(sc["id"], t, r), usage=u)
                m, pa = check_assistant(rep, "\n".join(users), sc["think"], sc["lang"])
                if m is not None and not pa:
                    break
                m = None
            if m is None:
                msgs.pop()
                users.pop()
                probs.append(f"assistant{t + 1}:{(pa or ['rejected'])[0].split(':')[0]}")
                break
            if turn_noise is not None:      # only turns that stay in the conversation carry noise meta
                user_noise_meta = merge_meta(user_noise_meta, turn_noise)
            msgs.append(m)
        n_user = len(users)
        drop = [] if n_user >= min_user_turns else (probs or ["too_short"])
        row = conv_row(f"{sc['id']}#chat", "synth_chat", msgs, language=sc["lang"], persona=sc["persona"],
                       task=sc["task"], teacher=teacher.name, user_sim=aux.name,
                       thinking_level="medium" if sc["think"] else "no_think") if not drop else None
        extra = {}
        if user_noise_meta is not None:
            extra["user_noise"] = user_noise_meta
        elif noisy:
            extra["noise"] = {"applied": bool(noise_kinds), "kinds": noise_kinds}
        return record("chat", sc["id"], row, drop, u, lang=sc["lang"], task=sc["task"], think=sc["think"],
                      user_turns=n_user, turn_problems=probs, **extra)

    return await run_items(scen, n, skip, concurrency, on_record, one)
