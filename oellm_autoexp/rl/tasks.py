"""Local jsonl task sets (prepared offline; MN5 compute nodes have no internet).

One task per line. Common fields::

    id            stable id (problem_id); default "<file>:<line>"
    messages      [{"role": "system"|"user", "content": ...}]   or
    prompt        user message text (``problem`` / ``question`` accepted for math sets)
    system        optional system prompt (overrides the agent default)
    verifier      {"type": "math"|"code"|"ifeval"|"qa"|"answer"|"fs_state"|"command"|
                   "calls"|"composite", ...}   (see rl/rewards)
    answer        shorthand for {"type": "math", "answer": ...} in math sets

Tool-use tasks additionally::

    tools         ["fs", "exec", "web", "read_file", ...]  (groups expand, see tools.TOOL_GROUPS)
    workspace     {"files": {path: content}, "archive": "/path/repo.tar.gz",
                   "image": "/path/swe_task.sif"}
    mock_api      {"state": {...}, "tools": [...]}            (see tools/mock_api.py)
    max_turns     per-task override
    web_seeds     {"queries": [...], "urls": [...]}           (recorder input only)

Paths may use environment variables (``$OELLM_RL_DATA/math/train.jsonl``) and globs.
"""

from __future__ import annotations

import glob
import gzip
import json
import os
import random
from pathlib import Path
from typing import Iterable, Sequence


def _expand(paths: str | Sequence[str]) -> list[str]:
    if isinstance(paths, str):
        paths = [paths]
    out: list[str] = []
    for p in paths:
        p = os.path.expanduser(os.path.expandvars(p))
        matches = sorted(glob.glob(p))
        if not matches:
            raise FileNotFoundError(f"no task file matches {p}")
        out += matches
    return out


def load_jsonl(paths: str | Sequence[str]) -> list[dict]:
    tasks = []
    for path in _expand(paths):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                task = json.loads(line)
                task.setdefault("id", f"{Path(path).name}:{lineno}")
                task["problem_id"] = str(task["id"])
                tasks.append(task)
    return tasks


class TaskSet:
    """Epoch-wise shuffled cycling over tasks; seed offset by $RANK so ranks differ."""

    def __init__(self, paths: str | Sequence[str], seed: int = 0, shuffle: bool = True,
                 limit: int | None = None, rank_offset: bool = True):
        self.tasks = load_jsonl(paths)
        if limit is not None:
            self.tasks = self.tasks[:limit]
        if not self.tasks:
            raise ValueError(f"empty task set: {paths}")
        rank = int(os.environ.get("RANK", "0")) if rank_offset else 0
        self._rng = random.Random(seed * 1_000_003 + rank)
        self.shuffle = shuffle
        self._order: list[int] = []

    def __len__(self) -> int:
        return len(self.tasks)

    def sample(self) -> dict:
        if not self._order:
            self._order = list(range(len(self.tasks)))
            if self.shuffle:
                self._rng.shuffle(self._order)
            self._order.reverse()
        return self.tasks[self._order.pop()]

    def state_dict(self) -> dict:
        """Sampler position (RL checkpoint state): RNG state + the rest of the current epoch."""
        return {"rng": self._rng.getstate(), "order": list(self._order), "n": len(self.tasks)}

    def load_state_dict(self, state: dict) -> None:
        if state.get("n") != len(self.tasks):
            raise ValueError(f"task set changed size ({state.get('n')} -> {len(self.tasks)})")
        self._rng.setstate(state["rng"])
        self._order = list(state["order"])

    def first(self, n: int) -> list[dict]:
        return self.tasks[:n]

    def __iter__(self) -> Iterable[dict]:
        return iter(self.tasks)
