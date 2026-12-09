#!/usr/bin/env python3
"""Arithmetic tasks for the end-to-end RL GPU test (oellm_autoexp.rl OellmMathAgent rows {problem, answer}).

    python make_math_tasks.py <out.jsonl> <n>
"""

import json
import random
import sys

out, n = sys.argv[1], int(sys.argv[2])
rng = random.Random(0)
with open(out, "w") as f:
    for i in range(n):
        a, b, c = rng.randint(2, 60), rng.randint(2, 60), rng.randint(2, 9)
        f.write(json.dumps({"problem": f"Compute ({a} + {b}) * {c}.", "answer": str((a + b) * c),
                            "problem_id": f"arith_{i}"}) + "\n")
print(f"wrote {n} tasks to {out}")
