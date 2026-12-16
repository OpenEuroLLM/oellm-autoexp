#!/usr/bin/env python3
"""Build the chat-aware packing plan of one anneal arm / phase from its rendered launch script
(docs/nucleus_hybrid_posttraining/anneal_packing.md §6). Every value comes from the run's own Megatron arguments, so
the plan's geometry check (blend hash, gbs, reference layout, phase, train_iters) passes by construction.

    # 0. render the run (no submission): the sbatch holds the exact pretrain_hybrid.py arguments
    python scripts/run_autoexp.py --dry-run --dry-run-root $D --config-name experiments/korbi/posttrain/anneal_final_mn5 \\
        --yes aux.anneal_mix=<mix>                       # (+ aux.late_mix=... aux.phase=2 for phase 2)
    S=$(find $D -name '*.sbatch' | head -1)
    # 1. the blend's dataset indices (ONE node, inside the training image; ~1 h for a large blend; skip if the run's
    #    cache entry exists) + optionally the index bundle
    python scripts/posttrain/anneal/prepare_anneal_chat_plan.py cache --sbatch $S [--bundle <prefix>]
    # 2. the plan (MN5 login node: chunked under the 300 s CPU limit, rerun until it exits 0) -> --packing-plan-path
    until python scripts/posttrain/anneal/prepare_anneal_chat_plan.py plan --sbatch $S; do [ $? -eq 3 ] || break; done
    # 3. the check through Megatron's datasets (inside the image; tokenizer from the run's arguments)
    python scripts/posttrain/anneal/prepare_anneal_chat_plan.py check --sbatch $S

The phase planned is the one the run trains: it starts at the last --phase-transition-iterations entry below
--exit-interval and ends at the next entry (or --train-iters). The plan directory is the run's --packing-plan-path
(the first entry: aux.chat_plans); complete.json in it releases the run's start condition.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def megatron_args(sbatch: str) -> list[str]:
    """The pretrain_*.py arguments of the launch line (backslash continuations)."""
    lines = open(sbatch).read().splitlines()
    i = next(k for k, line in enumerate(lines) if re.search(r"pretrain_(hybrid|gpt)\.py", line))
    out = []
    for line in lines[i + 1:]:
        cont = line.rstrip().endswith("\\")
        out.append(line.rstrip().rstrip("\\"))
        if not cont:
            break
    text = " ".join(out).rstrip()
    if text.endswith("'") and text.count("'") % 2:  # the launch line sits inside a quoted command
        text = text[:-1]
    return shlex.split(text)


def values(args: list[str]) -> dict[str, list[str]]:
    """--flag v1 v2 ... -> {flag: [v1, v2]} (flags without values: [])."""
    out, key = {}, None
    for t in args:
        if t.startswith("--"):
            key = t[2:]
            out[key] = []
        elif key is not None:
            out[key].append(t)
    return out


def phase(v: dict) -> tuple[int, int | None]:
    trans = [int(x) for x in ",".join(v.get("phase-transition-iterations", [])).split(",") if x]
    train_iters = int(v["train-iters"][0])
    exit_at = int(v["exit-interval"][0]) if v.get("exit-interval") else train_iters
    starts = [t for t in trans if t < exit_at]
    start = max(starts) if starts else 0
    nxt = [t for t in trans if t > start]
    return start, (min(nxt) if nxt else None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("show", "cache", "plan", "check"))
    ap.add_argument("--sbatch", required=True, help="the run's rendered launch script (run_autoexp.py --dry-run)")
    ap.add_argument("--out", default=None, help="plan directory (default: the run's first --packing-plan-path)")
    ap.add_argument("--world-size", type=int, default=None, help="cache: the run's world size (default nodes x 4)")
    ap.add_argument("--bundle", default=None, help="cache: also write the index bundle (--dataloader-index-bundle)")
    ap.add_argument("--max-cpu-s", type=float, default=250.0)
    ap.add_argument("--samples", type=int, default=32)
    a, extra = ap.parse_known_args()
    args = megatron_args(a.sbatch)
    v = values(args)
    start, nxt = phase(v)
    out = a.out or (v.get("packing-plan-path") or [None])[0]
    py = sys.executable
    if a.stage == "show":
        print(f"phase {start} -> {nxt or v['train-iters'][0]}, plan dir {out}, data {v['data-args-path'][0]}")
        return 0
    if a.stage == "cache":
        world = a.world_size
        if world is None:
            m = re.search(r"#SBATCH\s+--nodes[= ](\d+)", open(a.sbatch).read())
            world = int(m.group(1)) * 4 if m else 4
        drop = {"--packing-plan-path", "--packing-plan-boundaries", "--packing-plan-at-end"}
        keep, skip = [], False
        for t in args:  # the plan does not exist yet: build the datasets without it
            if t.startswith("--"):
                skip = t in drop
            if not skip:
                keep.append(t)
        cmd = [py, os.path.join(ROOT, "submodules", "Megatron-LM", "tools", "prepare_cache.py"), *keep,
               "--prepare-cache-world-size", str(world), "--prepare-cache-iteration", str(start)]
        if a.bundle:
            cmd += ["--write-index-bundle", a.bundle]
        env = {k: x for k, x in os.environ.items() if k != "CUDA_DEVICE_MAX_CONNECTIONS"}
        print(" ".join(shlex.quote(c) for c in cmd), flush=True)
        return subprocess.call(cmd, env=env)
    assert out, "no --packing-plan-path in the run's arguments (packing_plan_path null?): pass --out"
    common = ["--data-args-path", v["data-args-path"][0], "--data-cache-path", v["data-cache-path"][0]]
    if a.stage == "plan":
        cmd = [py, os.path.join(HERE, "build_chat_packing_plan.py"), *common,
               "--seq-length", v["seq-length"][0], "--global-batch-size", v["global-batch-size"][0],
               "--train-iters", v["train-iters"][0], "--phase-start", str(start),
               "--ref-dp", v["data-sampler-reference-dp-size"][0],
               "--ref-mbs", v["data-sampler-reference-micro-batch-size"][0], "--out", out,
               "--max-cpu-s", str(a.max_cpu_s), *extra]
        if nxt is not None:
            cmd += ["--next-phase", str(nxt)]
        if v.get("data-sampler-reference-global-batch-size"):
            cmd += ["--ref-gbs", v["data-sampler-reference-global-batch-size"][0]]
    else:
        tok = (v.get("tokenizer-model") or [None])[0]
        cmd = [py, os.path.join(HERE, "check_chat_packing_plan.py"), "--plan", out, *common,
               "--samples", str(a.samples), "--boundaries", (v.get("packing-plan-boundaries") or ["group"])[0],
               *(["--tokenizer", tok] if tok else []), *extra]
    print(" ".join(shlex.quote(c) for c in cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
