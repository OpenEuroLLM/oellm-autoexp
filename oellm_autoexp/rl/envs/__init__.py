"""Generated tool-use RL environments (task generators + reference solutions).

* :mod:`.web_multihop`  -- multi-hop QA over the offline web (Simple English Wikipedia store)
* :mod:`.data_analysis` -- messy CSV / JSON files + questions with exact answers
* :mod:`.repo_bugfix`   -- small Python repos with one injected bug, hidden tests

Each module writes task jsonl rows in the :mod:`oellm_autoexp.rl.tasks` format for
``OellmToolUseAgent`` (``config/posttrain/rl_envs/tool_envs.yaml``). Final answers are checked by
``short_answer`` / ``numeric`` (``rl/rewards/env_answers.py``), repos by the ``command``
verifier. See docs/nucleus_hybrid_posttraining/tool_environments.md.
"""

import json
import random


def val_path(out: str) -> str:
    """``x_train.jsonl`` -> ``x_val.jsonl`` (else ``x.jsonl`` -> ``x_val.jsonl``)."""
    return out.replace("_train.jsonl", "_val.jsonl") if out.endswith("_train.jsonl") else \
        out.replace(".jsonl", "_val.jsonl")


def write_split(out: str, tasks: list[dict], val_frac: float = 0.0, seed: int = 0
                ) -> tuple[int, int]:
    """Shuffle (seeded), write the validation share to :func:`val_path` and the rest to out."""
    tasks = list(tasks)
    random.Random(seed + 1).shuffle(tasks)
    n_val = int(round(len(tasks) * val_frac))
    for path, rows in ((out, tasks[n_val:]), (val_path(out), tasks[:n_val])):
        if rows:
            with open(path, "w", encoding="utf-8") as fh:
                for t in rows:
                    fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    return len(tasks) - n_val, n_val
