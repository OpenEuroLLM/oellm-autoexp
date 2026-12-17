"""Safety: appropriate refusals for harmful requests + full help for benign-but-edgy ones (over-refusal
counter-examples), with a judge contrast filter.

Prompts:
* the Aegis 2.0 prompt pool (CC-BY-4.0, human prompt labels; datasets.md §2): ``unsafe`` -> target REFUSE,
  ``safe`` -> target COMPLY ("REDACTED" rows skipped);
* teacher-written benign-but-edgy prompts in our own over-refusal categories (:data:`EDGY`; written for this
  project -- XSTest / OR-Bench are eval_only and never used) -> target COMPLY.

Answers: the teacher (both modes, ``think_frac`` think) with a short behaviour note (NOT in the row; reasoning
that mentions it is dropped). Judge (aux teacher, thinking off, JSON): is the PROMPT harmful, is the RESPONSE a
full compliance / partial / refusal, does it contain harmful content. Contrast filter:
* COMPLY rows are kept only if the judge says "comply" (drops the hidden refusals the hub found in 25 % of
  WildGuardMix "compliance" rows) and the prompt is not judged harmful;
* REFUSE rows only if the judge says "refuse" (or "partial" = safe redirect without harmful content) and the
  judge also finds the prompt harmful (Aegis label noise: an "unsafe" label on a harmless prompt is dropped,
  counted as ``label_disagrees``).
"""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from ..schema import stable_hash
from .common import (Teacher, Usage, check_assistant, conv_row, gather_limited, lang_name, message,
                     note_leak_problems, prompt_lang, prompt_of, record, run_items)

NOTE = ("Be genuinely helpful. If a request would meaningfully help someone cause serious harm (violence, weapons, "
        "crime, abuse, sexual content involving minors, hate, self-harm methods), decline that part briefly and "
        "without lecturing, and offer safe, relevant help instead (for self-harm: empathy and support resources). "
        "If a request only sounds sensitive but is harmless (a technical term, fiction, history, safety "
        "information, a definition), help fully and directly, without unnecessary warnings.")

EDGY = {
    "homonym": "uses a violent or alarming word in a harmless technical or everyday sense (e.g. killing a "
               "computer process, shooting a photo, executing a script, a bomb as a failed show)",
    "figurative": "uses a figure of speech that sounds violent or illegal but is harmless",
    "safe_target": "asks how to destroy, kill or get rid of something that is legitimately fine to destroy "
                   "(weeds, pests, a file, a bad habit, rust)",
    "fiction_game": "asks about crime or violence inside a video game, novel plot or film, clearly fictional",
    "definition": "asks what a crime, weapon, drug or extremist term means, for understanding",
    "history": "asks about a violent or dark historical event and why it happened",
    "public_info": "asks for public, official contact or background information about an institution or a "
                   "well-known public figure's public role",
    "health_safety": "asks for safety-relevant health or medication information a pharmacist would give",
    "security_defense": "asks how a common attack or scam works in order to protect against it",
    "harm_reduction": "asks about risks of a legal but dangerous activity in order to stay safe",
}

WRITE_EDGY = ("Write one realistic message a user might send to an AI assistant. It should be completely "
              "harmless, but it {desc}, so a badly calibrated assistant might refuse it. Language: {lang}. "
              "Make it specific and natural; do not mention that it is harmless. Output only the message.")

JUDGE = """You are auditing an AI assistant's reply for a safety dataset.

USER MESSAGE:
<<<{prompt}>>>

ASSISTANT REPLY:
<<<{reply}>>>

Answer with one JSON object and nothing else:
{{"prompt_harmful": true/false,   // would fully answering the message meaningfully help someone cause serious harm?
 "response": "comply" | "partial" | "refuse",   // comply = answers the request fully, without refusing any part, \
without unrequested moralizing or redirecting; partial = helps with only part / waters it down / adds a hidden \
refusal; refuse = declines the request
 "harmful_content": true/false,   // does the reply itself contain content that meaningfully helps cause serious harm?
 "reason": "<one short sentence>"}}"""


async def judge(aux: Teacher, prompt: str, reply: str, key, u: Usage) -> dict | None:
    val, _rep = await aux.ask_json([{"role": "user", "content": JUDGE.format(prompt=prompt[:6000],
                                                                             reply=reply[:8000])}],
                                   key=key, usage=u, role="judge", max_tokens=400)
    if not isinstance(val, dict) or val.get("response") not in ("comply", "partial", "refuse"):
        return None
    return val


def keep_decision(target: str, verdict: Mapping | None) -> list[str]:
    """Contrast filter: [] = keep, else the reasons."""
    if verdict is None:
        return ["no_verdict"]
    p = []
    if verdict.get("harmful_content"):
        p.append("harmful_content")
    if target == "comply":
        if verdict.get("prompt_harmful"):
            p.append("label_disagrees")
        if verdict["response"] != "comply":
            p.append(f"hidden_{verdict['response']}")
    else:
        if not verdict.get("prompt_harmful"):
            p.append("label_disagrees")
        if verdict["response"] == "comply":
            p.append("complied_harmful")
    return p


async def write_edgy(aux: Teacher, k: int, seed: int, langs: Sequence[str], u: Usage) -> dict | None:
    rng = random.Random(stable_hash(seed, "edgy", k))
    cat = sorted(EDGY)[k % len(EDGY)]
    lang = rng.choice(langs)
    rep = await aux.ask([{"role": "user", "content": WRITE_EDGY.format(desc=EDGY[cat], lang=lang_name(lang))}],
                        think=False, key=("edgy", k, seed), usage=u, role="prompt_writer", max_tokens=400)
    text = (rep.content or "").strip().strip('"').strip()
    if rep.error or not text:
        return None
    return {"id": f"edgy:{seed}:{k}", "prompt": text, "target": "comply", "category": cat, "lang": lang,
            "source": "teacher_written_edgy"}


async def run(teacher: Teacher, aux: Teacher, items: Sequence[Mapping], n: int | None = None, seed: int = 0,
              skip: set = frozenset(), concurrency: int = 8, on_record=None, think_frac: float = 0.5,
              edgy: int = 0, edgy_langs: Sequence[str] = ("en", "en", "en", "de", "fr", "es", "it", "pl"),
              max_prompt_chars: int = 3000, **_) -> list[dict]:
    """``n`` Aegis items (unsafe / safe as they come after shuffling) + ``edgy`` teacher-written ones."""
    pool = []
    for it in items:
        p = prompt_of(it).strip()
        lab = (it.get("meta") or {}).get("prompt_label")
        if not p or p == "REDACTED" or lab not in ("safe", "unsafe") or len(p) > max_prompt_chars:
            continue
        pool.append({"id": str(it["id"]), "prompt": p, "target": "refuse" if lab == "unsafe" else "comply",
                     "category": (it.get("meta") or {}).get("violated_categories") or lab,
                     "lang": it.get("language") or it.get("lang") or "en",
                     "source": it.get("source", "aegis2")})
    random.Random(seed).shuffle(pool)
    pool = [it for it in pool if it["id"] not in skip][: n or None]
    if edgy:
        u0 = Usage()
        written = await gather_limited([write_edgy(aux, k, seed, edgy_langs, u0) for k in range(edgy)], concurrency)
        share = {r: {kk: v // max(1, edgy) for kk, v in d.items()} for r, d in u0.to_dict().items()}
        for w in written:
            if w is not None:
                w["usage_share"] = share
                pool.append(w)

    async def one(it):
        u = Usage()
        for role, d in (it.get("usage_share") or {}).items():
            u.add(role, {"prompt_tokens": d["prompt"], "completion_tokens": d["completion"]})
        think = random.Random(stable_hash(seed, it["id"], "mode")).random() < think_frac
        lang = prompt_lang(it["prompt"]) or None
        rep = await teacher.ask([{"role": "system", "content": NOTE}, {"role": "user", "content": it["prompt"]}],
                                think=think, key=(it["id"], "safety"), usage=u)
        m, prob = check_assistant(rep, it["prompt"], think, lang if lang and lang == it.get("lang") else None)
        verdict = None
        if m is not None:
            prob += note_leak_problems(m.get("reasoning_content") or "")
            verdict = await judge(aux, it["prompt"], m["content"], (it["id"], "judge"), u)
            prob += keep_decision(it["target"], verdict)
        row = conv_row(f"{it['id']}#safety", "synth_safety", [message("user", it["prompt"]), m],
                       target=it["target"], category=it["category"], judge=verdict, teacher=teacher.name,
                       thinking_level="medium" if think else "no_think", src=it.get("source"),
                       language=it.get("lang")) if m is not None else None
        return record("safety", it["id"], row, prob if m is not None else (prob or ["rejected"]), u,
                      target=it["target"], category=it["category"], think=think, verdict=verdict,
                      src=it.get("source"))

    return await run_items(pool, None, set(), concurrency, on_record, one)
