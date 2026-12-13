"""Regeneration of licence-blocked chat data: the blocked datasets give SEEDS only.

The blocked sources (datasets.md §2; registry decision ``seed_only``):
* Dolci-Instruct-SFT (GPT-4.1 responses) -- no-think instruct / chat seeds;
* Dolci-Think-SFT safety subsets (CoCoNot / WildGuardMix / WildJailbreak prompts, GPT-written) -- safety seeds;
* Silo-SFT-v1 EN + EU (Gemma-4 responses) -- think seeds; EU-language prompts become bridge rows;
* EuroMultiSynth-Instruct (Gemma-4) -- EU no-think seeds;
* SmolTalk2 multi-turn IF (GPT-4o personas) -- multi-turn IF seeds (the user turns).

What is used from a seed row: the USER turns only. Loaders drop every assistant turn when they read the row; the
teacher never sees an original response. Per seed:
1. the aux teacher rewrites each user turn (same request, same language, constraints / numbers / names / code
   kept, different wording); a rewrite that is identical to the seed, in another language or empty drops the seed;
2. the teacher writes a completely fresh response in the mode the target block needs (``SOURCES[...]["mode"]``:
   nothink / think / bridge / safety (think-or-not + judge contrast filter) / mtif (multi-turn, one fresh answer
   per rewritten user turn, then one judge call: does every answer follow all instructions given so far));
3. the usual filters (convert checks, loops, language, English reasoning for bridge rows, note leaks).
Every row records ``meta.provenance = {"seed_dataset", "seed_id", "seed_source", "regenerated_by",
"prompt_rewritten": true}``.

Prompt provenance still matters: a seed prompt that itself comes from an excluded source (Llama-written Magpie
prompts, NC sets, benchmark-derived sets) is skipped by ``EXCLUDED_PROMPT_SOURCES``.
"""

from __future__ import annotations

import ast
import json
import random
from typing import Iterator, Mapping, Sequence

from ..schema import stable_hash
from .bridge import answer_bridge
from .common import (EU_LANGS, Teacher, Usage, check_assistant, conv_row, message, prompt_lang,
                     record, run_items)
from .safety import NOTE as SAFETY_NOTE
from .safety import judge as safety_judge

REGENERATED_BY = "DeepSeek-V4.1-Flash"

SOURCES = {
    "dolci_instruct": {"repo": "allenai/Dolci-Instruct-SFT", "mode": "nothink"},
    "dolci_think_safety": {"repo": "allenai/Dolci-Think-SFT-7B", "mode": "safety"},
    "silo_en": {"repo": "LumiOpen/Silo-SFT-v1", "mode": "think"},
    "silo_bridge": {"repo": "LumiOpen/Silo-SFT-v1", "mode": "bridge"},
    "euromultisynth": {"repo": "openeurollm/EuroMultiSynth-Instruct", "mode": "nothink"},
    "smoltalk2_mtif": {"repo": "HuggingFaceTB/smoltalk2", "mode": "mtif"},
}

# prompt sources whose PROMPTS are not licence-clean (datasets.md §1-§2): skipped even as seeds
EXCLUDED_PROMPT_SOURCES = ("magpie", "no_robots", "norobots", "tulu-3-sft-mixture", "openhermes", "lmsys",
                           "sharegpt", "ultrachat", "smoltalk", "perfectblend")
SAFETY_SOURCES = ("wildguard", "wildjailbreak", "coconot")

REWRITE = """Rewrite the following user message so that it asks for exactly the same thing in different words.
Keep: the language ({lang}), every constraint and formatting requirement, all numbers, names, quoted text, code \
and data verbatim. Do not answer it, do not add anything. Output only the rewritten message.

MESSAGE:
<<<
{text}
>>>"""

MTIF_JUDGE = """Below is a conversation. For every assistant turn decide whether it follows ALL instructions the \
user has given so far in the conversation (formatting, length, content constraints), not only the latest one.
Return one JSON object and nothing else: {{"turns": [{{"i": 1, "follows": true/false}}, ...]}}

{conv}"""


# ------------------------------------------------------------------------------------------------ seeds

def _user_turns(messages) -> list[str]:
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except json.JSONDecodeError:
            messages = ast.literal_eval(messages)
    out = []
    for m in messages or []:
        role = m.get("role") or m.get("from")
        if role in ("user", "human"):
            c = m.get("content") if "content" in m else m.get("value")
            out.append(str(c or ""))
    return out


def _seed(name: str, sid, turns: list[str], source: str, lang: str | None) -> dict:
    return {"id": f"{name}:{sid}", "seed_dataset": SOURCES[name]["repo"], "seed_id": str(sid), "seed_source": source,
            "turns": turns, "lang": lang, "mode": SOURCES[name]["mode"], "name": name}


def _excluded(source: str) -> bool:
    s = (source or "").lower()
    return any(x in s for x in EXCLUDED_PROMPT_SOURCES)


def _parquet(path: str, row_group: int = 0, columns=None) -> list[dict]:
    import pyarrow.parquet as pq

    if path.startswith("datasets/"):
        from huggingface_hub import HfFileSystem

        f = HfFileSystem().open(path, block_size=4 << 20)
    else:
        f = path
    pf = pq.ParquetFile(f)
    return pf.read_row_group(min(row_group, pf.metadata.num_row_groups - 1), columns=columns).to_pylist()


def load_seeds(name: str, n: int, seed: int = 0, local_dolci_instruct: str | None = None,
               max_chars: int = 3000) -> Iterator[dict]:
    """Up to ``n`` seeds of one source (user turns only). Reads one row group / a byte range, never a whole set."""
    rng = random.Random(stable_hash(seed, name))
    got = 0

    def ok(turns):
        return turns and all(t.strip() for t in turns) and sum(len(t) for t in turns) <= max_chars

    if name == "dolci_instruct":
        import glob

        files = sorted(glob.glob(local_dolci_instruct or "~/.cache/huggingface/hub/datasets--allenai--"
                                 "Dolci-Instruct-SFT/snapshots/*/data/*.parquet"))
        if not files:
            import os

            files = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--allenai--"
                                                        "Dolci-Instruct-SFT/snapshots/*/data/*.parquet")))
        rows = _parquet(rng.choice(files), rng.randrange(100))
        rng.shuffle(rows)
        for r in rows:
            turns = _user_turns(r["messages"])[:1]
            if ok(turns) and not _excluded(r.get("source_dataset") or ""):
                yield _seed(name, r["id"], turns, r.get("source_dataset") or "", prompt_lang(turns[0]))
                got += 1
                if got >= n:
                    return
    elif name == "dolci_think_safety":
        for k in rng.sample(range(156), 156):
            path = f"datasets/allenai/Dolci-Think-SFT-7B/data/train-{k:05d}-of-00156.parquet"
            src = _parquet(path, 0, ["dataset_source"])
            if not any(any(x in str(s.get("dataset_source", "")).lower() for x in SAFETY_SOURCES) for s in src):
                continue
            for r in _parquet(path, 0):
                if any(x in str(r.get("dataset_source", "")).lower() for x in SAFETY_SOURCES):
                    turns = _user_turns(r["messages"])[:1]
                    if ok(turns):
                        yield _seed(name, r["id"], turns, r["dataset_source"], prompt_lang(turns[0]))
                        got += 1
                        if got >= n:
                            return
    elif name in ("silo_en", "silo_bridge"):
        import os
        import urllib.request

        url = "https://huggingface.co/datasets/LumiOpen/Silo-SFT-v1/resolve/main/data/train-00000-of-00032.jsonl"
        req = urllib.request.Request(url, headers={"Range": "bytes=0-8000000",
                                                   "Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}"})
        raw = urllib.request.urlopen(req, timeout=120).read().decode("utf-8", "ignore").splitlines()[:-1]
        rng.shuffle(raw)
        for line in raw:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            lang = r.get("language")
            if (name == "silo_en") != (lang == "en") or (name == "silo_bridge" and lang not in EU_LANGS):
                continue
            turns = _user_turns(r["messages"])[:1]
            if ok(turns) and not _excluded(r.get("source", "")):
                yield _seed(name, r["prompt_id"], turns, r.get("source", ""), lang)
                got += 1
                if got >= n:
                    return
    elif name == "euromultisynth":
        langs = [x for x in EU_LANGS if x not in ("no",)] + ["no"]
        per = max(1, n // 6)
        for lang in rng.sample(langs, len(langs)):
            rows = _parquet(f"datasets/openeurollm/EuroMultiSynth-Instruct/data/{lang}/train-00000-of-00001.parquet",
                            0, ["id", "language", "messages"])
            rng.shuffle(rows)
            for r in rows[:per]:
                turns = _user_turns(r["messages"])[:1]
                if ok(turns):
                    yield _seed(name, r["id"], turns, "EuroMultiSynth", lang)
                    got += 1
                    if got >= n:
                        return
    elif name == "smoltalk2_mtif":
        rows = _parquet("datasets/HuggingFaceTB/smoltalk2/SFT/multi_turn_reasoning_if_think-00000-of-00001.parquet",
                        rng.randrange(29), ["messages", "source"])
        rng.shuffle(rows)
        for i, r in enumerate(rows):
            turns = _user_turns(r["messages"])[:4]
            if len(turns) >= 2 and ok(turns):
                yield _seed(name, f"{stable_hash(json.dumps(turns)):x}", turns, r.get("source", ""), "en")
                got += 1
                if got >= n:
                    return
    else:
        raise ValueError(name)


# ------------------------------------------------------------------------------------------------ regeneration

async def rewrite(aux: Teacher, text: str, lang: str, key, u: Usage) -> tuple[str | None, list[str]]:
    from .common import lang_name

    rep = await aux.ask([{"role": "user", "content": REWRITE.format(lang=lang_name(lang), text=text)}], think=False,
                        key=key, usage=u, role="rewriter", max_tokens=2000)
    new = (rep.content or "").strip().strip("<>").strip()
    if rep.error or not new:
        return None, ["rewrite_failed"]
    p = []
    if " ".join(new.split()).lower() == " ".join(text.split()).lower():
        p.append("rewrite_identical")
    if len(new) > 2.5 * len(text) + 200:
        p.append("rewrite_too_long")
    from ..lid import detect
    from .common import same_lang

    if min(len(new.split()), len(text.split())) >= 8 and not same_lang(detect(new)[0], detect(text)[0]):
        p.append("rewrite_lang")
    return new, p


def provenance(sd: Mapping) -> dict:
    return {"seed_dataset": sd["seed_dataset"], "seed_id": sd["seed_id"], "seed_source": sd["seed_source"],
            "regenerated_by": REGENERATED_BY, "prompt_rewritten": True}


async def regen_one(teacher: Teacher, aux: Teacher, sd: Mapping, think_frac: float = 0.5) -> dict:
    u = Usage()
    lang = sd.get("lang") or "en"
    turns = []
    for i, t in enumerate(sd["turns"]):
        new, p = await rewrite(aux, t, lang, (sd["id"], "rw", i), u)
        if p or new is None:
            return record("regen", sd["id"], None, p or ["rewrite_failed"], u, name=sd["name"])
        turns.append(new)
    prov = provenance(sd)
    mode = sd["mode"]
    src = f"regen_{sd['name']}"
    if mode == "bridge":
        rec = await answer_bridge(teacher, {"id": sd["id"], "prompt": turns[0], "lang": lang,
                                            "source": sd["seed_dataset"]}, u, source=src)
        for row in rec["rows"]:
            row["meta"]["provenance"] = prov
        rec["gen"] = "regen"
        rec["meta"]["name"] = sd["name"]
        return rec
    if mode in ("nothink", "think"):
        think = mode == "think"
        rep = await teacher.ask([{"role": "user", "content": turns[0]}], think=think, key=(sd["id"], "ans"), usage=u)
        m, prob = check_assistant(rep, turns[0], think, lang if prompt_lang(turns[0]) else None, turns[0])
        row = conv_row(f"{sd['id']}#regen", src, [message("user", turns[0]), m], provenance=prov, language=lang,
                       thinking_level="medium" if think else "no_think", teacher=teacher.name) if m else None
        return record("regen", sd["id"], row, prob if m else (prob or ["rejected"]), u, name=sd["name"])
    if mode == "safety":
        think = random.Random(stable_hash(sd["id"], "mode")).random() < think_frac
        rep = await teacher.ask([{"role": "system", "content": SAFETY_NOTE}, {"role": "user", "content": turns[0]}],
                                think=think, key=(sd["id"], "ans"), usage=u)
        m, prob = check_assistant(rep, turns[0], think)
        verdict = None
        if m is not None:
            verdict = await safety_judge(aux, turns[0], m["content"], (sd["id"], "judge"), u)
            if verdict is None:
                prob.append("no_verdict")
            else:   # no human label: the judge's prompt verdict sets the target, the reply must match it
                if verdict.get("harmful_content"):
                    prob.append("harmful_content")
                if verdict.get("prompt_harmful") and verdict["response"] == "comply":
                    prob.append("complied_harmful")
                if not verdict.get("prompt_harmful") and verdict["response"] != "comply":
                    prob.append(f"hidden_{verdict['response']}")
        row = conv_row(f"{sd['id']}#regen", src, [message("user", turns[0]), m], provenance=prov, judge=verdict,
                       target="refuse" if (verdict or {}).get("prompt_harmful") else "comply",
                       thinking_level="medium" if think else "no_think", teacher=teacher.name) if m else None
        return record("regen", sd["id"], row, prob if m else (prob or ["rejected"]), u, name=sd["name"],
                      verdict=verdict)
    if mode == "mtif":
        think = random.Random(stable_hash(sd["id"], "mode")).random() < think_frac
        msgs: list[dict] = []
        for i, t in enumerate(turns):
            msgs.append(message("user", t))
            rep = await teacher.ask([{"role": x["role"], "content": x["content"]} for x in msgs], think=think,
                                    key=(sd["id"], "ans", i), usage=u)
            m, prob = check_assistant(rep, t, think, "en")
            if m is None or prob:
                return record("regen", sd["id"], None, [f"turn{i + 1}:{(prob or ['rejected'])[0]}"], u,
                              name=sd["name"])
            msgs.append(m)
        conv = "\n\n".join(f"{'USER' if x['role'] == 'user' else 'ASSISTANT ' + str(j // 2 + 1)}: {x['content']}"
                           for j, x in enumerate(msgs))
        val, _ = await aux.ask_json([{"role": "user", "content": MTIF_JUDGE.format(conv=conv[:30000])}],
                                    key=(sd["id"], "judge"), usage=u, role="judge", max_tokens=400)
        verd = {int(v.get("i", 0)): bool(v.get("follows")) for v in (val or {}).get("turns", [])
                if isinstance(v, dict)} if isinstance(val, dict) else {}
        prob = [] if verd and all(verd.get(i + 1) for i in range(len(turns))) else ["judge_not_following"]
        row = conv_row(f"{sd['id']}#regen", src, msgs, provenance=prov, turns=len(turns),
                       thinking_level="medium" if think else "no_think", teacher=teacher.name)
        return record("regen", sd["id"], row, prob, u, name=sd["name"], verdicts=verd)
    raise ValueError(mode)


async def run(teacher, aux, items: Sequence[Mapping] = (), n: int | None = 12, seed: int = 0,
              skip: set = frozenset(), concurrency: int = 4, on_record=None, sources: Sequence[str] = tuple(SOURCES),
              think_frac: float = 0.5, **_) -> list[dict]:
    """``items``: seeds written by ``synth_data.py regen-seeds`` (else loaded here, ``n`` per source)."""
    seeds = list(items) or [s for name in sources for s in load_seeds(name, n or 12, seed)]
    return await run_items(seeds, None, skip, concurrency, on_record, lambda sd: regen_one(teacher, aux, sd,
                                                                                          think_frac))
