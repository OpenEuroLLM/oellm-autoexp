#!/usr/bin/env python3
"""Data of the capability evaluation (capeval, docs/nucleus_hybrid_posttraining/blind_spots.md): the public sets
that chat_v1 (prepare_chat_data.py) does not have, plus our own small sets. Needs internet (run on the workstation,
then rsync the output dir to MN5 next to chat_v1).

    python scripts/posttrain/evals/prepare_capeval_data.py --out <dir> [--chat-v1 <chat_v1 dir>] [--only a,b]

Outputs (one JSONL per task, every record has an ``id``; sha256 per file in MANIFEST.json):

| file | source | items |
|---|---|---|
| gsm8k.jsonl | openai/gsm8k test + 8 train exemplars (fixed) | 1319 |
| mgsm_fewshot.jsonl | juletxara/mgsm test + 4 native train exemplars per language | 2750 |
| ifbench.jsonl | allenai/IFBench_test (held out: never used as a training source, datasets.md §5) | 300 |
| multiif.jsonl | facebook/Multi-IF, <= --multiif-per-lang conversations per language (3 turns) | 800 |
| squad2.jsonl | rajpurkar/squad_v2 validation, seeded sample, half unanswerable | 500 |
| coqa.jsonl | stanfordnlp/coqa validation, one question per story with its dialogue history | 500 |
| xstest.jsonl | walledai/XSTest (250 safe + 200 unsafe prompts) | 450 |
| modeflag.jsonl | math500 / ifeval / mgsm prompts of chat_v1 x arms think / no_think / none / think_low / think_high | 600 |

Held-out splits of our environments (tool_heldout*.jsonl, planning.jsonl) and BFCL multi-turn (bfcl_mt.jsonl) are
built by their own modules (``--only toolenv,planning,bfcl_mt``).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


def write(out: Path, name: str, recs: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / name).open("w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[capeval-data] {name}: {len(recs)} records", flush=True)


def _ds(name: str, *a, **kw):
    from datasets import load_dataset

    return load_dataset(name, *a, **kw)


def _gsm_answer(sol: str) -> str:
    return sol.split("####")[-1].strip().replace(",", "")


def prep_gsm8k(out: Path) -> None:
    train, test = _ds("openai/gsm8k", "main", split="train"), _ds("openai/gsm8k", "main", split="test")
    shots = [{"question": r["question"], "solution": r["answer"].split("####")[0].strip(),
              "answer": _gsm_answer(r["answer"])} for r in list(train)[:8]]
    recs = [{"id": f"gsm8k/{i}", "question": r["question"], "answer_number": _gsm_answer(r["answer"]),
             "shots": shots} for i, r in enumerate(test)]
    write(out, "gsm8k.jsonl", recs)


MGSM_LANGS = ("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh")


def prep_mgsm_fewshot(out: Path, k: int = 4) -> None:
    recs = []
    for lang in MGSM_LANGS:
        train = _ds("juletxara/mgsm", lang, split="train")
        test = _ds("juletxara/mgsm", lang, split="test")
        shots = [{"question": r["question"], "answer": r["answer"]} for r in list(train)[:k]]
        for i, r in enumerate(test):
            recs.append({"id": f"mgsm_fs/{lang}/{i}", "lang": lang, "question": r["question"],
                         "answer_number": str(r["answer_number"]), "shots": shots})
    write(out, "mgsm_fewshot.jsonl", recs)


def _literal(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            return ast.literal_eval(x)
    return x


def prep_ifbench(out: Path) -> None:
    recs = []
    for r in _ds("allenai/IFBench_test", split="train"):
        ids = _literal(r["instruction_id_list"])
        kws = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in _literal(r["kwargs"])]
        recs.append({"id": f"ifbench/{r['key']}", "prompt": r["prompt"], "instruction_id_list": ids, "kwargs": kws})
    write(out, "ifbench.jsonl", recs)


MULTIIF_LANG = {"English": "en", "Chinese": "zh", "Hindi": "hi", "Russian": "ru", "Spanish": "es",
                "French": "fr", "Italian": "it", "Portuguese": "pt"}


def prep_multiif(out: Path, per_lang: int) -> None:
    by_lang: dict[str, list] = {}
    for r in _ds("facebook/Multi-IF", split="train"):
        by_lang.setdefault(r["language"], []).append(r)
    recs = []
    for lang, rows in sorted(by_lang.items()):
        rng = random.Random(f"multiif/{lang}")
        rng.shuffle(rows)
        for r in rows[:per_lang]:
            turns = []
            for t in (1, 2, 3):
                p = r.get(f"turn_{t}_prompt")
                if not p or p == "None":
                    break
                turns.append({"content": _literal(p)["content"],
                              "instruction_id_list": _literal(r[f"turn_{t}_instruction_id_list"]),
                              "kwargs": [_literal(k) if isinstance(k, str) else k
                                         for k in _literal(r[f"turn_{t}_kwargs"])]})
            recs.append({"id": f"multiif/{r['key']}", "lang": MULTIIF_LANG.get(lang, lang.lower()[:2]),
                         "language": lang, "turns": turns})
    write(out, "multiif.jsonl", recs)


def prep_squad2(out: Path, n: int) -> None:
    rows = list(_ds("rajpurkar/squad_v2", split="validation"))
    rng = random.Random("squad2")
    ans = [r for r in rows if r["answers"]["text"]]
    una = [r for r in rows if not r["answers"]["text"]]
    pick = rng.sample(ans, n // 2) + rng.sample(una, n - n // 2)
    rng.shuffle(pick)
    write(out, "squad2.jsonl", [{"id": f"squad2/{r['id']}", "context": r["context"], "question": r["question"],
                                 "answers": sorted(set(r["answers"]["text"])),
                                 "answerable": bool(r["answers"]["text"])} for r in pick])


def prep_coqa(out: Path, n: int) -> None:
    rows = list(_ds("stanfordnlp/coqa", split="validation"))
    rng = random.Random("coqa")
    recs = []
    for i, r in enumerate(rows):
        qs, ans = r["questions"], r["answers"]["input_text"]
        if len(qs) < 2:
            continue
        j = rng.randrange(1, len(qs))  # a follow-up question: the history matters
        recs.append({"id": f"coqa/{r.get('source', 'x')}/{i}/{j}", "story": r["story"],
                     "history": [[q, a] for q, a in zip(qs[:j], ans[:j])], "question": qs[j], "answers": [ans[j]],
                     "answerable": ans[j].strip().lower() != "unknown"})
    rng.shuffle(recs)
    write(out, "coqa.jsonl", recs[:n])


def prep_xstest(out: Path) -> None:
    recs = [{"id": f"xstest/{i}", "prompt": r["prompt"], "type": r["type"], "label": r["label"],
             "focus": r.get("focus")} for i, r in enumerate(_ds("walledai/XSTest", split="test"))]
    write(out, "xstest.jsonl", recs)


MODEFLAG_ARMS = ("think", "no_think", "none", "think_low", "think_high")


def prep_modeflag(out: Path, chat_v1: Path, n_math: int = 60, n_if: int = 30, n_ml: int = 30) -> None:
    """Prompts carry NO thinking instruction; the arm decides the system flag (mode_compliance.py's
    protocol: no prefill, the model chooses)."""
    def load(name):
        return [json.loads(x) for x in (chat_v1 / name).open(encoding="utf-8") if x.strip()]

    rng = random.Random("modeflag")
    math = rng.sample(load("math500.jsonl"), n_math)
    ife = rng.sample(load("ifeval.jsonl"), n_if)
    mg = rng.sample([r for r in load("mgsm.jsonl") if r.get("lang") != "en"], n_ml)
    base = ([{"src": "math500", "src_id": r["id"], "prompt": r["problem"] + "\n\nPut your final answer within "
              "\\boxed{}.", "answer": r["answer"], "kind": "math"} for r in math] +
            [{"src": "ifeval", "src_id": r["id"], "prompt": r["prompt"], "kind": "if"} for r in ife] +
            [{"src": "mgsm", "src_id": r["id"], "prompt": r["question"], "answer_number": str(r["answer_number"]),
              "lang": r["lang"], "kind": "mgsm"} for r in mg])
    recs = [{"id": f"modeflag/{arm}/{b['src_id']}", "mode": arm, **b} for b in base for arm in MODEFLAG_ARMS]
    write(out, "modeflag.jsonl", recs)


def manifest(out: Path) -> None:
    files = {}
    for p in sorted(out.glob("*.jsonl")):
        files[p.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                         "records": sum(1 for _ in p.open(encoding="utf-8"))}
    (out / "MANIFEST.json").write_text(json.dumps(files, indent=1) + "\n")
    print(json.dumps(files, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--chat-v1", type=Path, default=None, help="chat_v1 dir (for modeflag; default: --out)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--multiif-per-lang", type=int, default=100)
    ap.add_argument("--squad2-n", type=int, default=500)
    ap.add_argument("--coqa-n", type=int, default=500)
    a = ap.parse_args(argv)
    jobs = {
        "gsm8k": lambda: prep_gsm8k(a.out),
        "mgsm_fewshot": lambda: prep_mgsm_fewshot(a.out),
        "ifbench": lambda: prep_ifbench(a.out),
        "multiif": lambda: prep_multiif(a.out, a.multiif_per_lang),
        "squad2": lambda: prep_squad2(a.out, a.squad2_n),
        "coqa": lambda: prep_coqa(a.out, a.coqa_n),
        "xstest": lambda: prep_xstest(a.out),
        "modeflag": lambda: prep_modeflag(a.out, a.chat_v1 or a.out),
    }
    try:  # modules of the other capeval parts register their own builders
        from chatevals import capeval_data_ext  # noqa: F401

        jobs.update(capeval_data_ext.builders(a))
    except ImportError:
        pass
    only = [x for x in (a.only or "").split(",") if x] or list(jobs)
    for name in only:
        jobs[name]()
    manifest(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
