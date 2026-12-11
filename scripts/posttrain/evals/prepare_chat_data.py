#!/usr/bin/env python3
"""Download (where there is internet) and normalise the chat-eval datasets into one directory of
jsonl files, the ``--data-dir`` of chat_eval.py. Small (~150 MB, LiveCodeBench tests dominate);
stage it to the clusters afterwards (rsync / hpctransfer).

    python scripts/posttrain/evals/prepare_chat_data.py --out <dir> [--raw <hf download dir>]

Sources (HF datasets): HuggingFaceH4/aime_2024, math-ai/aime25, HuggingFaceH4/MATH-500,
Idavidrein/gpqa (gated: needs an HF token with access), google/IFEval, evalplus/humanevalplus,
evalplus/mbppplus, gorilla-llm/Berkeley-Function-Calling-Leaderboard (v3 AST categories),
juletxara/mgsm, livecodebench/code_generation_lite (test6.jsonl = release v6, contests
2025-01..2025-04). RULER-lite (32k) is generated here (synthetic, seeded).
Judged tasks (group ``judged``, not in the default selection): Arena-Hard-v2.0 (lmarena-ai/arena-hard-auto,
Apache-2.0; 750 prompts, baselines o3-mini-2025-01-31 for hard prompts and gemini-2.0-flash-001 for creative
writing, as upstream) and AlpacaEval 2 (tatsu-lab/alpaca_eval GitHub, data CC BY-NC 4.0: research use only;
805 instructions, baseline gpt4_1106_preview).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path


def fetch(raw: Path, repo: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    local = raw / repo.replace("/", "__")
    path = local / filename
    if path.exists() and path.stat().st_size > 0:
        return path
    return Path(hf_hub_download(repo, filename, repo_type="dataset", local_dir=str(local)))


def write(out: Path, name: str, recs: list[dict]) -> None:
    path = out / name
    with path.open("w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    print(f"{name}: {len(recs)} records, sha256 {digest}")


def prep_math(raw: Path, out: Path) -> None:
    import pandas as pd

    df = pd.read_parquet(fetch(raw, "HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet"))
    write(out, "aime24.jsonl", [{"id": f"aime24/{r['id']}", "problem": r["problem"],
                                 "answer": str(r["answer"]), "url": r.get("url")}
                                for r in df.to_dict("records")])
    rows = [json.loads(x) for x in fetch(raw, "math-ai/aime25", "test.jsonl").open()]
    write(out, "aime25.jsonl", [{"id": f"aime25/{r['id']}", "problem": r["problem"],
                                 "answer": str(r["answer"])} for r in rows])
    rows = [json.loads(x) for x in fetch(raw, "HuggingFaceH4/MATH-500", "test.jsonl").open()]
    write(out, "math500.jsonl", [{"id": r["unique_id"], "problem": r["problem"],
                                  "answer": r["answer"], "subject": r["subject"],
                                  "level": r["level"]} for r in rows])


def prep_gpqa(raw: Path, out: Path) -> None:
    import pandas as pd

    df = pd.read_csv(fetch(raw, "Idavidrein/gpqa", "gpqa_diamond.csv"))
    recs = []
    for r in df.to_dict("records"):
        opts = [str(r["Correct Answer"]).strip()] + [str(r[f"Incorrect Answer {i}"]).strip()
                                                     for i in (1, 2, 3)]
        order = list(range(4))
        random.Random(f"gpqa/{r['Record ID']}").shuffle(order)
        choices = [opts[i] for i in order]
        recs.append({"id": f"gpqa/{r['Record ID']}", "question": str(r["Question"]).strip(),
                     "choices": choices, "answer_letter": "ABCD"[order.index(0)],
                     "domain": r.get("High-level domain")})
    write(out, "gpqa_diamond.jsonl", recs)


def prep_ifeval(raw: Path, out: Path) -> None:
    rows = [json.loads(x) for x in fetch(raw, "google/IFEval", "ifeval_input_data.jsonl").open()]
    write(out, "ifeval.jsonl", [{"id": f"ifeval/{r['key']}", **r} for r in rows])


def prep_evalplus(raw: Path, out: Path) -> None:
    import pandas as pd

    rows = [json.loads(x) for x in fetch(raw, "evalplus/humanevalplus", "test.jsonl").open()]
    write(out, "humanevalplus.jsonl", [{
        "id": r["task_id"], "prompt_code": r["prompt"], "prompt_text": r["prompt"],
        "entry_point": r["entry_point"], "test": r["test"],
        "check_call": f"check({r['entry_point']})"} for r in rows])
    df = pd.read_parquet(fetch(raw, "evalplus/mbppplus",
                               "data/test-00000-of-00001-d5781c9c51e02795.parquet"))
    recs = []
    for r in df.to_dict("records"):
        tests = list(r["test_list"])
        m = re.search(r"assertion\((\w+)\(\*inp\)", r["test"])
        entry = m.group(1) if m else re.search(r"def\s+(\w+)\s*\(", r["code"]).group(1)
        recs.append({"id": f"Mbpp/{r['task_id']}", "prompt_text": f'"""\n{r["prompt"]}\n{tests[0]}\n"""\n',
                     "entry_point": entry, "test": r["test"],
                     "test_imports": list(r["test_imports"])})
    write(out, "mbppplus.jsonl", recs)


def prep_lcb(raw: Path, out: Path) -> None:
    path = fetch(raw, "livecodebench/code_generation_lite", "test6.jsonl")
    recs = []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        recs.append({"id": f"lcb/{r['question_id']}", "title": r["question_title"],
                     "content": r["question_content"], "platform": r["platform"],
                     "contest_date": r["contest_date"], "difficulty": r["difficulty"],
                     "starter_code": r["starter_code"], "public_test_cases": r["public_test_cases"],
                     "private_test_cases": r["private_test_cases"], "metadata": r["metadata"]})
    recs.sort(key=lambda r: (r["contest_date"], r["id"]))
    write(out, "livecodebench_v6.jsonl", recs)


BFCL_CATEGORIES = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance")


def prep_bfcl(raw: Path, out: Path, per_category: int) -> None:
    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    recs = []
    for cat in BFCL_CATEGORIES:
        qs = [json.loads(x) for x in fetch(raw, repo, f"BFCL_v3_{cat}.json").open()]
        answers = {}
        if cat != "irrelevance":
            answers = {a["id"]: a["ground_truth"] for a in (
                json.loads(x) for x in fetch(raw, repo, f"possible_answer/BFCL_v3_{cat}.json").open())}
        rng = random.Random(f"bfcl/{cat}")
        pick = sorted(rng.sample(range(len(qs)), min(per_category, len(qs))))
        for i in pick:
            q = qs[i]
            recs.append({"id": f"bfcl/{q['id']}", "category": cat, "messages": q["question"][0],
                         "functions": q["function"], "ground_truth": answers.get(q["id"])})
    write(out, "bfcl_v3_subset.jsonl", recs)


MGSM_LANGS = ("en", "de", "es", "fr", "ru", "zh", "ja", "th", "sw", "bn", "te")


def prep_mgsm(raw: Path, out: Path) -> None:
    import pandas as pd

    recs = []
    for lang in MGSM_LANGS:
        df = pd.read_parquet(fetch(raw, "juletxara/mgsm", f"{lang}/test-00000-of-00001.parquet"))
        for i, r in enumerate(df.to_dict("records")):
            recs.append({"id": f"mgsm/{lang}/{i}", "lang": lang, "question": r["question"],
                         "answer_number": r["answer_number"]})
    write(out, "mgsm.jsonl", recs)


# --------------------------------------------------------------------------- RULER-lite

NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
WORDS = ("amber anchor apple arrow aspen atlas autumn badge bamboo banner basil beacon bison blossom "
         "breeze bronze cactus canyon carbon cedar chalk cherry cinder clover cobalt comet copper "
         "coral cosmos crane crystal cypress dahlia delta desert dune ember falcon fern fjord "
         "flint forest fossil garnet geyser ginger glacier granite harbor hazel heron horizon "
         "iris island ivory jade jasper juniper kelp kestrel lagoon lantern lava lemon lilac "
         "linen lotus lunar magnet maple marble meadow mesa meteor mint mosaic nectar nickel "
         "nova oak oasis obsidian ocean olive onyx orbit orchid otter pebble pepper pine plume "
         "prairie prism quartz quill raven reef ridge river rocket ruby saffron sage sapphire "
         "sequoia shadow silver solar spruce summit tango thistle thunder tidal timber topaz "
         "tulip tundra velvet violet walnut willow zephyr").split()
RULER_HEADER = ("Some special magic {kind} are hidden within the following text. Make sure to "
                "memorize it. I will quiz you about the {kind} afterwards.\n")


AH2 = "data/arena-hard-v2.0"
AH2_BASELINES = {"hard_prompt": "o3-mini-2025-01-31", "creative_writing": "gemini-2.0-flash-001"}
ALPACA_BASELINE_URL = ("https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/main/results/"
                       "gpt4_1106_preview/model_outputs.json")


def _ah2_answers(path: Path) -> dict[str, str]:
    out = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        c = r["messages"][-1]["content"]
        out[r["uid"]] = c.get("answer", "") if isinstance(c, dict) else str(c)
    return out


def prep_judged(raw: Path, out: Path) -> None:
    import urllib.request

    qs = [json.loads(x) for x in fetch(raw, "lmarena-ai/arena-hard-auto", f"{AH2}/question.jsonl").open()]
    base = {cat: _ah2_answers(fetch(raw, "lmarena-ai/arena-hard-auto", f"{AH2}/model_answer/{m}.jsonl"))
            for cat, m in AH2_BASELINES.items()}
    write(out, "arenahard_v2.jsonl", [
        {"id": f"ah2/{q['uid']}", "prompt": q["prompt"], "category": q["category"],
         "subcategory": q.get("subcategory"), "lang": q.get("language"),
         "baseline": base[q["category"]].get(q["uid"]), "baseline_model": AH2_BASELINES[q["category"]]}
        for q in qs if base.get(q["category"], {}).get(q["uid"])])
    path = raw / "alpaca_eval" / "gpt4_1106_preview_model_outputs.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(ALPACA_BASELINE_URL, timeout=300) as r:
            path.write_bytes(r.read())
    rows = json.loads(path.read_text(encoding="utf-8"))
    write(out, "alpacaeval.jsonl", [
        {"id": f"alpaca/{i}", "prompt": r["instruction"], "category": r["dataset"], "lang": "English",
         "baseline": r["output"], "baseline_model": r["generator"]} for i, r in enumerate(rows)])


def _insert(lines: list[str], items: list[str], rng: random.Random) -> list[str]:
    out = list(lines)
    for it in items:
        out.insert(rng.randrange(len(out) + 1), it)
    return out


def ruler_lite(n_per: int = 25, noise_reps: int = 1400, seed: int = 1234) -> list[dict]:
    rng = random.Random(seed)
    recs = []
    base = [NOISE] * noise_reps

    def key():
        return f"{rng.choice(WORDS)}-{rng.choice(WORDS)}"

    def num():
        return str(rng.randrange(1_000_000, 9_999_999))

    for i in range(n_per):
        k, v = key(), num()
        ctx = _insert(base, [f"One of the special magic numbers for {k} is: {v}. "], rng)
        recs.append({"id": f"ruler/niah_single/{i}", "subtask": "niah_single",
                     "context": RULER_HEADER.format(kind="numbers") + "".join(ctx),
                     "question": f"What is the special magic number for {k} mentioned in the provided text?",
                     "expected": [v]})
    for i in range(n_per):
        keys = list({key() for _ in range(80)})
        target = keys[0]
        vals = {kk: num() for kk in keys}
        needles = [f"One of the special magic numbers for {kk} is: {vals[kk]}. " for kk in keys]
        ctx = _insert(base, needles, rng)
        recs.append({"id": f"ruler/niah_multikey/{i}", "subtask": "niah_multikey",
                     "context": RULER_HEADER.format(kind="numbers") + "".join(ctx),
                     "question": f"What is the special magic number for {target} mentioned in the provided text?",
                     "expected": [vals[target]]})
    for i in range(n_per):
        k = key()
        vs = [num() for _ in range(4)]
        ctx = _insert(base, [f"One of the special magic numbers for {k} is: {v}. " for v in vs], rng)
        recs.append({"id": f"ruler/niah_multivalue/{i}", "subtask": "niah_multivalue",
                     "context": RULER_HEADER.format(kind="numbers") + "".join(ctx),
                     "question": (f"What are all the special magic numbers for {k} mentioned in the "
                                  "provided text? List all of them."),
                     "expected": vs})
    for i in range(n_per):
        names = [f"{''.join(rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ') for _ in range(5))}"
                 for _ in range(5)]
        v = str(rng.randrange(10_000, 99_999))
        chain = [f"VAR {names[0]} = {v}. "] + [f"VAR {names[j]} = VAR {names[j - 1]}. "
                                              for j in range(1, 5)]
        lines = list(base)
        positions = sorted(rng.sample(range(len(lines) + 1), 5))
        for off, (pos, stmt) in enumerate(zip(positions, chain)):
            lines.insert(pos + off, stmt)
        recs.append({"id": f"ruler/vt/{i}", "subtask": "vt",
                     "context": ("Memorize and track the chain(s) of variable assignment hidden in "
                                 "the following text.\n\n" + "".join(lines)),
                     "question": (f"Question: Find all variables that are assigned the value {v} in "
                                  "the text above. List all of them."),
                     "expected": names})
    for r in recs:
        r["approx_tokens"] = round(len(r["context"]) / 4.2)
    return recs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default=None, help="HF download dir (default <out>/_raw)")
    ap.add_argument("--only", default=None, help="comma list of groups: math,gpqa,ifeval,evalplus,"
                    "lcb,bfcl,mgsm,ruler,judged (judged is opt-in)")
    ap.add_argument("--bfcl-per-category", type=int, default=100)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(args.raw) if args.raw else out / "_raw"
    raw.mkdir(parents=True, exist_ok=True)
    groups = {
        "math": lambda: prep_math(raw, out),
        "gpqa": lambda: prep_gpqa(raw, out),
        "ifeval": lambda: prep_ifeval(raw, out),
        "evalplus": lambda: prep_evalplus(raw, out),
        "lcb": lambda: prep_lcb(raw, out),
        "bfcl": lambda: prep_bfcl(raw, out, args.bfcl_per_category),
        "mgsm": lambda: prep_mgsm(raw, out),
        "ruler": lambda: write(out, "ruler32k_lite.jsonl", ruler_lite()),
        "judged": lambda: prep_judged(raw, out),
    }
    sel = args.only.split(",") if args.only else [g for g in groups if g != "judged"]
    for g in sel:
        groups[g]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
