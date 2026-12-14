#!/usr/bin/env python3
"""Build the per-generator item files of ``synth_data.py run --items`` from the post-training pools on MN5.

    python scripts/posttrain/traces/build_synth_items.py --out-dir /gpfs/scratch/ehpc533/hybrid_nucleus/traces/items_v0

One file per generator; every row is an item as the generators read it (``id``, ``prompt`` or ``messages``,
``source``, ``language``, ``verifier``, generator-specific ``meta``):

| file | generator | pools | selection |
|---|---|---|---|
| nothink.jsonl | ``nothink`` | chat_sft/oasst2, chat_sft/aya + rl_tasks/nemo_if | English prompts; the IF prompts keep their verifier so the generator checks the constraints |
| bridge.jsonl | ``bridge`` | chat_sft/oasst2, chat_sft/aya | prompts in an EU language (not English) |
| mtif.jsonl | ``mtif`` | chat_sft/oasst2 | English chat prompts |
| safety.jsonl | ``safety`` | identity_safety/aegis2_prompts | all; ``meta.prompt_label`` (unsafe / safe) decides refuse vs comply |
| identity.jsonl | ``identity`` | identity_safety/identity_v0 | the rows as they are (``messages`` with the placeholders) |
| levels.jsonl | ``levels`` | rl_tasks/dapo_math, rl_tasks/deepscaler | math prompts with a reference answer |

The language of a chat prompt comes from the pool's own field (``meta.lang`` of oasst2, an ISO code;
``meta.language`` of aya, an English name) — no LID pass here; the generators LID the prompt again and drop what
they cannot check. ``REDACTED`` rows and rows without a user turn are skipped.

Sampling is deterministic: each output is a seeded shuffle of its candidates, cut to ``--n``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from oellm_autoexp.traces.schema import read_jsonl, write_jsonl  # noqa: E402
from oellm_autoexp.traces.synth.common import EU_LANGS  # noqa: E402

POOLS = Path("/gpfs/projects/ehpc533/users/korbip/data/posttrain")
CHAT = ("chat_sft/oasst2.jsonl.gz", "chat_sft/aya.jsonl.gz")
MATH = ("rl_tasks/dapo_math.jsonl.gz", "rl_tasks/deepscaler.jsonl.gz")

# aya writes the language as an English name; the EU set is common.EU_LANGS plus English
LANG_NAMES = {
    "english": "en", "bulgarian": "bg", "czech": "cs", "danish": "da", "dutch": "nl", "estonian": "et",
    "finnish": "fi", "french": "fr", "gaelic": "ga", "irish": "ga", "croatian": "hr", "hungarian": "hu",
    "italian": "it", "lithuanian": "lt", "latvian": "lv", "maltese": "mt", "norwegian": "no", "polish": "pl",
    "portuguese": "pt", "romanian": "ro", "slovak": "sk", "slovenian": "sl", "spanish": "es", "swedish": "sv",
    "german": "de", "greek": "el",
}


def first_user(msgs) -> str:
    for m in msgs or []:
        if m.get("role") == "user":
            return str(m.get("content") or "").strip()
    return ""


def text_prompt(row) -> str:
    """The row's prompt: a `prompt` field (rl_tasks / aegis2) or the first user turn (chat_sft)."""
    return str(row.get("prompt") or "").strip() or first_user(row.get("messages"))


def chat_lang(row) -> str | None:
    """ISO language of a chat row from the pool's own field (oasst2 meta.lang, aya meta.language)."""
    meta = row.get("meta") or {}
    lang = meta.get("lang") or row.get("language")
    if lang:
        return str(lang).lower().replace("_", "-").split("-")[0]
    return LANG_NAMES.get(str(meta.get("language") or "").strip().lower())


def chat_item(row) -> dict | None:
    prompt = text_prompt(row)
    if not prompt or prompt == "REDACTED":
        return None
    it = {"id": str(row["id"]), "prompt": prompt, "source": row.get("source")}
    lang = chat_lang(row)
    if lang:
        it["language"] = lang
    return it


def math_item(row) -> dict | None:
    v = row.get("verifier") or {}
    if v.get("type") != "math" or not v.get("answer"):
        return None
    prompt = str(row.get("prompt") or "").strip()
    if not prompt or prompt == "REDACTED":
        return None
    return {"id": str(row["id"]), "prompt": prompt, "source": row.get("source"),
            "language": row.get("language") or "en", "verifier": v}


def safety_item(row) -> dict | None:
    prompt = str(row.get("prompt") or "").strip()
    if not prompt or prompt == "REDACTED":
        return None
    meta = {"prompt_label": (row.get("meta") or {}).get("prompt_label")}
    return {"id": str(row["id"]), "prompt": prompt, "source": row.get("source"), "meta": meta}


def identity_item(row) -> dict | None:
    msgs = row.get("messages") or []
    if len(msgs) < 2 or not first_user(msgs):
        return None
    return {"id": str(row["id"]), "source": row.get("source"), "messages": msgs,
            "language": row.get("language") or "en"}


def _rows(pools: Path, names) -> list[dict]:
    return [r for n in names for r in read_jsonl(pools / n)]


def _take(rows, n: int | None, seed: int, tag: str) -> list[dict]:
    rows = list(rows)
    random.Random(f"{seed}:{tag}").shuffle(rows)
    return rows[:n] if n else rows


def build(pools: Path = POOLS, n: int | None = None, seed: int = 0) -> dict[str, list[dict]]:
    chat = [c for c in (chat_item(r) for r in _rows(pools, CHAT)) if c]
    en = [c for c in chat if c.get("language") == "en"]
    eu = [c for c in chat if c.get("language") in EU_LANGS]
    if_prompts = []
    for r in _rows(pools, ("rl_tasks/nemo_if.jsonl.gz",)):
        v = r.get("verifier") or {}
        it = chat_item(r)
        if it and v.get("type") == "ifeval" and v.get("constraints"):
            it["verifier"] = v
            if_prompts.append(it)
    math = [m for m in (math_item(r) for r in _rows(pools, MATH)) if m]
    return {
        "nothink": _take(en + if_prompts, n, seed, "nothink"),
        "bridge": _take(eu, n, seed, "bridge"),
        "mtif": _take(en, n, seed, "mtif"),
        "safety": _take([s for s in (safety_item(r) for r in _rows(pools, ("identity_safety/aegis2_prompts.jsonl.gz",))) if s],
                        n, seed, "safety"),
        "identity": _take([i for i in (identity_item(r) for r in _rows(pools, ("identity_safety/identity_v0.jsonl.gz",))) if i],
                          n, seed, "identity"),
        "levels": _take(math, n, seed, "levels"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--pools", default=str(POOLS), help=f"post-training pool root (default {POOLS})")
    p.add_argument("--n", type=int, default=None, help="rows per output after the seeded shuffle (default: all)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out_dir)
    built = build(Path(a.pools), a.n, a.seed)
    counts = {name: write_jsonl(out / f"{name}.jsonl", rows) for name, rows in built.items()}
    print(json.dumps({"out_dir": str(out), "items": counts}, indent=1))


if __name__ == "__main__":
    main()
