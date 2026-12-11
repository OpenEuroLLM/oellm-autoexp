#!/usr/bin/env python3
"""GSM8K (offline HF hub cache) -> RL task rows {problem, answer, problem_id} for OellmMathAgent.

    python make_gsm8k_tasks.py <out_dir> [--hub DIR]
-> <out_dir>/gsm8k_train.jsonl, <out_dir>/gsm8k_test.jsonl (answer = the number after '####').
"""

import argparse
import glob
import json
import os

import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--hub", default="/gpfs/projects/ehpc533/users/korbip/data/flag_evals/hf_home/hub/datasets--openai--gsm8k")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
for split in ("train", "test"):
    files = sorted(glob.glob(f"{args.hub}/snapshots/*/main/{split}-*.parquet"))
    assert files, f"no {split} parquet under {args.hub}"
    rows = pq.read_table(files[0]).to_pylist()
    out = f"{args.out_dir}/gsm8k_{split}.jsonl"
    with open(out, "w") as f:
        for i, r in enumerate(rows):
            ans = r["answer"].split("####")[-1].strip().replace(",", "")
            f.write(json.dumps({"problem": r["question"], "answer": ans, "problem_id": f"gsm8k_{split}_{i}"}) + "\n")
    print(f"{out}: {len(rows)} tasks")
