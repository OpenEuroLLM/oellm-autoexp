"""Synthetic file-system tool-use tasks with checkable end states (procedural, seeded).

    python -m oellm_autoexp.rl.synth_fs --n 5000 --seed 0 --out fs_tasks.jsonl

Each family builds a small randomized workspace, an instruction, and an exact verifier
(``fs_state`` / ``answer`` / hidden-test ``command``). Families are deliberately varied in
what they need: reading, counting, editing, moving, computing, fixing code. The answer is
never stored in the workspace; hidden tests are copied in only after the episode.
"""

from __future__ import annotations

import argparse
import json
import random
import string
from typing import Callable

WORDS = ("alpha bravo cedar delta ember falcon granite harbor iris juniper kestrel lumen "
         "maple nectar onyx pepper quartz raven sierra tundra umber velvet willow xenon "
         "yarrow zephyr").split()
NAMES = ("Ada Alan Barbara Claude Dennis Edsger Frances Grace Hedy Ivan John Katherine "
         "Linus Margaret Niklaus Ole Peter Radia Sophie Tim Ursula Vint Whitfield").split()
LEVELS = ("INFO", "DEBUG", "WARN", "ERROR")


def _ident(rng: random.Random) -> str:
    return "_".join(rng.sample(WORDS, 2))


def fam_count_lines(rng):
    n = rng.randint(30, 120)
    lines, errors = [], 0
    for i in range(n):
        lvl = rng.choices(LEVELS, weights=(6, 3, 2, 1))[0]
        errors += lvl == "ERROR"
        lines.append(f"2026-11-{rng.randint(1, 28):02d} 12:{i % 60:02d}:00 {lvl} "
                     f"{rng.choice(WORDS)} request {rng.randint(1000, 9999)}")
    return {
        "prompt": "How many lines in logs/server.log have log level ERROR? "
                  "Give the number in <answer></answer> tags.",
        "workspace": {"files": {"logs/server.log": "\n".join(lines) + "\n",
                                "logs/README": "Rotated daily.\n"}},
        "verifier": {"type": "answer", "exact": [str(errors)]},
    }


def fam_move_file(rng):
    name, year = rng.choice(WORDS), rng.randint(2019, 2025)
    content = "\n".join(rng.sample(NAMES, 5)) + "\n"
    return {
        "prompt": f"Move notes/{name}.txt to archive/{year}/{name}_{year}.txt (create folders "
                  "as needed). Do not change its content.",
        "workspace": {"files": {f"notes/{name}.txt": content, "notes/todo.txt": "nothing\n"}},
        "verifier": {"type": "fs_state", "files": {f"archive/{year}/{name}_{year}.txt": content,
                                                   "notes/todo.txt": "nothing\n"},
                     "absent": [f"notes/{name}.txt"]},
        # the fs tools cannot delete a file: a move needs the shell
        "tools": ["fs", "exec"],
    }


def fam_edit_config(rng):
    keys = rng.sample(["timeout", "retries", "port", "workers", "cache_mb", "log_level"], 4)
    vals = {k: str(rng.randint(1, 500)) for k in keys}
    target = rng.choice(keys)
    new = str(int(vals[target]) + rng.randint(1, 50))
    body = "[server]\n" + "".join(f"{k} = {v}\n" for k, v in vals.items())
    expected = body.replace(f"{target} = {vals[target]}\n", f"{target} = {new}\n")
    return {
        "prompt": f"In settings/app.ini set {target} to {new}. Leave everything else unchanged.",
        "workspace": {"files": {"settings/app.ini": body}},
        "verifier": {"type": "fs_state", "files": {"settings/app.ini": expected}},
    }


def fam_csv_total(rng):
    rows = [(rng.choice(NAMES), rng.randint(1, 999)) for _ in range(rng.randint(8, 40))]
    who = rng.choice(rows)[0]
    total = sum(a for n, a in rows if n == who)
    csv = "name,amount\n" + "".join(f"{n},{a}\n" for n, a in rows)
    return {
        "prompt": f"Compute the sum of the amount column in data/sales.csv for rows whose name is "
                  f"{who}, and write just that number to report/total.txt.",
        "workspace": {"files": {"data/sales.csv": csv}},
        "verifier": {"type": "fs_state", "files": {"report/total.txt": str(total)}},
    }


def fam_sort_unique(rng):
    names = [rng.choice(NAMES) for _ in range(rng.randint(10, 30))]
    return {
        "prompt": "Write the distinct names from people.txt, sorted alphabetically, one per "
                  "line, to people_sorted.txt.",
        "workspace": {"files": {"people.txt": "\n".join(names) + "\n"}},
        "verifier": {"type": "fs_state",
                     "files": {"people_sorted.txt": {"lines": sorted(set(names))},
                               "people.txt": "\n".join(names) + "\n"}},
    }


def fam_find_definition(rng):
    files, target = {}, _ident(rng)
    owner = rng.randint(0, 4)
    for i in range(5):
        fns = [_ident(rng) for _ in range(3)]
        if i == owner:
            fns[rng.randint(0, 2)] = target
        files[f"src/pkg/mod_{i}.py"] = "".join(f"def {f}(x):\n    return x\n\n" for f in fns)
    files["src/main.py"] = f"from pkg import *\nprint({target}(1))\n"
    return {
        "prompt": f"Which file defines the function {target}? Answer with its path relative to "
                  "/workspace in <answer></answer> tags.",
        "workspace": {"files": files},
        "verifier": {"type": "answer", "exact": [f"src/pkg/mod_{owner}.py",
                                                 f"/workspace/src/pkg/mod_{owner}.py"]},
    }


def fam_rename_identifier(rng):
    old, new = _ident(rng), _ident(rng)
    files = {}
    for i in range(rng.randint(2, 4)):
        files[f"lib/part{i}.py"] = (f"from lib.core import {old}\n\n\ndef use_{i}():\n"
                                    f"    return {old}({i})\n")
    files["lib/core.py"] = f"def {old}(v):\n    return v * 2\n"
    checks = {p: {"contains": [new], "not_contains": [old]} for p in files}
    return {
        "prompt": f"Rename the function {old} to {new} everywhere in lib/ (definition and all "
                  "uses).",
        "workspace": {"files": files},
        "tools": ["fs", "exec"],
        "verifier": {"type": "composite", "require_all": True, "parts": [
            {"type": "fs_state", "files": checks},
            {"type": "command", "command": f"python3 -c 'from lib.part0 import use_0; "
                                           f"from lib.core import {new}; assert use_0() == 0'"},
        ]},
    }


def fam_fix_bug(rng):
    a, b = rng.randint(2, 9), rng.randint(2, 9)
    op, wrong, fn = rng.choice([("+", "-", "add"), ("*", "+", "mul"), ("-", "+", "sub")])
    exp = eval(f"{a}{op}{b}")  # noqa: S307 - constants only
    code = f'def {fn}(a, b):\n    """Return a {op} b."""\n    return a {wrong} b\n'
    test = f"from calc import {fn}\n\n\ndef test_{fn}():\n    assert {fn}({a}, {b}) == {exp}\n"
    return {
        "prompt": f"The function {fn} in calc.py does not do what its docstring says. Fix it. "
                  "You can run Python to check.",
        "workspace": {"files": {"calc.py": code}},
        "tools": ["fs", "exec"],
        "verifier": {"type": "command", "clean": ["tests_hidden"],
                     "files": {"tests_hidden/test_calc.py": test},
                     "command": f"python3 -c 'import sys; sys.path.insert(0, \".\"); "
                                f"from tests_hidden.test_calc import test_{fn}; test_{fn}()'"},
    }


def fam_json_update(rng):
    data = {"name": rng.choice(WORDS), "version": f"1.{rng.randint(0, 9)}.0",
            "features": rng.sample(WORDS, 3)}
    feat = rng.choice([w for w in WORDS if w not in data["features"]])
    expected = dict(data, features=data["features"] + [feat])
    return {
        "prompt": f"Append \"{feat}\" to the features list in package.json (keep valid JSON).",
        "workspace": {"files": {"package.json": json.dumps(data, indent=2) + "\n"}},
        "verifier": {"type": "fs_state", "files": {"package.json": {"json": expected}}},
    }


def fam_concat_parts(rng):
    n = rng.randint(3, 7)
    parts = {i: "".join(rng.choices(string.ascii_lowercase + " ", k=40)) + "\n"
             for i in range(1, n + 1)}
    files = {f"chunks/part_{i:02d}.txt": t for i, t in parts.items()}
    return {
        "prompt": "Concatenate the files in chunks/ in numeric order into full.txt.",
        "workspace": {"files": files},
        "verifier": {"type": "fs_state",
                     "files": {"full.txt": {"exact": "".join(parts[i] for i in range(1, n + 1))}}},
    }


FAMILIES: dict[str, Callable[[random.Random], dict]] = {
    "count_lines": fam_count_lines,
    "move_file": fam_move_file,
    "edit_config": fam_edit_config,
    "csv_total": fam_csv_total,
    "sort_unique": fam_sort_unique,
    "find_definition": fam_find_definition,
    "rename_identifier": fam_rename_identifier,
    "fix_bug": fam_fix_bug,
    "json_update": fam_json_update,
    "concat_parts": fam_concat_parts,
}


def generate(n: int, seed: int = 0, families: list[str] | None = None) -> list[dict]:
    rng = random.Random(seed)
    fams = families or list(FAMILIES)
    tasks = []
    for i in range(n):
        fam = fams[i % len(fams)]
        task = FAMILIES[fam](random.Random(rng.getrandbits(64)))
        task.setdefault("tools", ["fs"])
        task["id"] = f"synth_fs/{fam}/{seed}/{i}"
        task["family"] = fam
        tasks.append(task)
    return tasks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    with open(args.out, "w", encoding="utf-8") as fh:
        for task in generate(args.n, args.seed, args.families):
            fh.write(json.dumps(task, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
