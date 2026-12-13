"""Synthetic problems: teachers write new problems from seed topics; IF prompts get verifiable
constraints programmatically.

* :func:`generate_problems` (math / science short-answer): the teacher gets a seed topic, a
  difficulty and a few style examples and returns JSON {"problem", "answer"}. A problem is
  kept only if ``k_check`` independent solutions by the teacher (fresh requests, no access to
  the proposed answer) agree with the proposed answer in at least ``min_agree`` cases
  (math_verifier equivalence) -- self-consistency is the only verification a synthetic answer
  can get without a reference. Output: PoolItem(source="synth_<teacher>", verifier math).
* :func:`augment_if` (instruction following): a base prompt (chat pool) + 1-3 constraints
  sampled from the checkers we have (rl/rewards/instruction.py), rendered as natural-language
  instructions; the verifier is exact by construction. No model needed.

Decontaminate synthetic items like any other source (the teacher may reproduce benchmark
problems it memorized).
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from typing import Mapping, Sequence

from oellm_autoexp.rl.rewards.math_verifier import answers_equivalent, extract_answer

from ..schema import PoolItem, stable_hash

PROPOSE = (
    "Write one new, self-contained {domain} problem about: {topic}. Difficulty: {difficulty} "
    "(on a scale from 'school' to 'olympiad'). The problem must have a single, short, exact final "
    "answer (a number, expression, or short phrase) that can be checked automatically; no proofs, "
    "no multiple choice. Do not copy a known competition problem.{examples}\n\n"
    'Reply with JSON only: {{"problem": "...", "answer": "..."}}'
)
SOLVE_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
_JSON = re.compile(r"\{.*\}", re.S)


def parse_proposal(text: str) -> dict | None:
    from ..convert import split_inline_reasoning

    _r, visible, _c = split_inline_reasoning(text)
    m = _JSON.search(visible or text)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(d, dict) or not str(d.get("problem", "")).strip() or not str(d.get("answer", "")).strip():
        return None
    if len(str(d["answer"])) > 120:
        return None
    return {"problem": str(d["problem"]).strip(), "answer": str(d["answer"]).strip()}


async def generate_problems(client, teacher: str, topics: Sequence[Mapping], k_check: int = 4,
                            min_agree: int = 3, sampling: Mapping | None = None, extra_body: Mapping | None = None,
                            concurrency: int = 64, seed: int = 0) -> tuple[list[PoolItem], dict]:
    """topics: [{"topic", "domain" (math|science), "difficulty", "examples": [problem, ...]}]."""
    sem = asyncio.Semaphore(concurrency)
    sampling = dict(sampling or {"temperature": 1.0, "top_p": 0.95, "max_tokens": 16384})
    stats = {"proposed": 0, "parsed": 0, "kept": 0, "rejected_disagree": 0}

    async def one(i, t):
        ex = t.get("examples") or []
        examples = ("\n\nStyle examples (do not reuse):\n" + "\n---\n".join(ex[:3])) if ex else ""
        prompt = PROPOSE.format(domain=t.get("domain", "math"), topic=t["topic"],
                                difficulty=t.get("difficulty", "competition"), examples=examples)
        async with sem:
            res = await client.chat([{"role": "user", "content": prompt}], n=1,
                                    sampling={**sampling, "seed": stable_hash(seed, i) % 2 ** 31},
                                    extra_body=extra_body)
        stats["proposed"] += 1
        prop = parse_proposal(res.choices[0].content if not res.choices[0].reasoning else
                              res.choices[0].content)
        if prop is None:
            return None
        stats["parsed"] += 1
        async with sem:
            sol = await client.chat([{"role": "user", "content": f"{prop['problem']}\n\n{SOLVE_SUFFIX}"}],
                                    n=k_check, sampling=sampling, extra_body=extra_body)
        agree = sum(1 for c in sol.choices
                    if (a := extract_answer(c.content)) is not None and answers_equivalent(a, prop["answer"]))
        if agree < min_agree:
            stats["rejected_disagree"] += 1
            return None
        stats["kept"] += 1
        return PoolItem(id=f"synth_{teacher}:{stable_hash(prop['problem']):016x}", source=f"synth_{teacher}",
                        domain=t.get("domain", "math"), prompt=f"{prop['problem']}\n\n{SOLVE_SUFFIX}",
                        verifier={"type": "math", "answer": prop["answer"]}, licence="generated",
                        meta={"topic": t["topic"], "synth_agree": f"{agree}/{k_check}",
                              "synth_difficulty": t.get("difficulty")})
    out = await asyncio.gather(*(one(i, t) for i, t in enumerate(topics)))
    return [x for x in out if x is not None], stats


# ---------------------------------------------------------------- IF augmentation

def _word(rng):
    return rng.choice(["innovation", "balance", "river", "harmony", "evidence", "journey", "network", "garden"])


CONSTRAINT_MAKERS = {
    "num_words_max": lambda r: ({"type": "num_words", "max": (n := r.choice([50, 80, 120, 200]))},
                                f"Answer in at most {n} words."),
    "num_words_min": lambda r: ({"type": "num_words", "min": (n := r.choice([150, 250, 400]))},
                                f"Your answer must contain at least {n} words."),
    "keywords": lambda r: ({"type": "keywords_include", "keywords": [w := _word(r)]},
                           f"Include the word \"{w}\" in your answer."),
    "forbidden": lambda r: ({"type": "keywords_exclude", "keywords": [w := _word(r)]},
                            f"Do not use the word \"{w}\" anywhere in your answer."),
    "lowercase": lambda r: ({"type": "all_lowercase"}, "Write your entire answer in lowercase letters only."),
    "no_commas": lambda r: ({"type": "no_commas"}, "Do not use any commas in your answer."),
    "bullets": lambda r: ({"type": "num_bullets", "n": (n := r.choice([3, 4, 5]))},
                          f"Format your answer as exactly {n} Markdown bullet points using \"* \"."),
    "title": lambda r: ({"type": "title"}, "Give your answer a title wrapped in double angular brackets, like <<title>>."),
    "end_phrase": lambda r: ({"type": "end_phrase", "phrase": (p := r.choice(["Is there anything else I can help with?",
                                                                               "Let me know if you have questions."]))},
                             f"End your answer with the exact phrase \"{p}\" and nothing after it."),
    "postscript": lambda r: ({"type": "postscript", "marker": "P.S."}, "At the end of your answer, add a postscript starting with \"P.S.\"."),
    "highlights": lambda r: ({"type": "num_highlights", "min": (n := r.choice([2, 3]))},
                             f"Highlight at least {n} sections of your answer with Markdown, e.g. *highlighted section*."),
    "json": lambda r: ({"type": "json_format"}, "Wrap your entire output in JSON format."),
}
_CONFLICTS = [{"num_words_max", "num_words_min"}, {"json", "bullets"}, {"json", "title"}, {"json", "end_phrase"},
              {"json", "postscript"}, {"lowercase", "title"}, {"json", "highlights"}, {"json", "lowercase"},
              {"lowercase", "end_phrase"}]  # infeasible: the fixed end phrases have capitals


def augment_if(base: Sequence[PoolItem], n_constraints: tuple[int, int] = (1, 3), seed: int = 0) -> list[PoolItem]:
    out = []
    names = sorted(CONSTRAINT_MAKERS)
    for it in base:
        rng = random.Random(stable_hash(seed, it.id))
        k = rng.randint(*n_constraints)
        chosen: list[str] = []
        for name in rng.sample(names, len(names)):
            if len(chosen) >= k:
                break
            if any({name, c} <= s for c in chosen for s in _CONFLICTS):
                continue
            chosen.append(name)
        specs, texts = zip(*(CONSTRAINT_MAKERS[c](rng) for c in chosen))
        out.append(PoolItem(id=f"ifaug:{it.id}", source=f"ifaug_{it.source}", domain="if",
                            prompt=it.user_text().rstrip() + "\n\n" + " ".join(texts),
                            verifier={"type": "ifeval", "constraints": list(specs)}, licence=it.licence,
                            language=it.language, meta={"base_id": it.id, "constraints": chosen}))
    return out
