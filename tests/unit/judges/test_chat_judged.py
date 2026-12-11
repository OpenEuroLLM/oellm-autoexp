"""Judged chat-eval tasks (arenahard_v2 / alpacaeval) end to end: fake generation server, mock judge."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVALS = ROOT / "scripts" / "posttrain" / "evals"
if str(EVALS) not in sys.path:
    sys.path.insert(0, str(EVALS))

from chatevals import runner  # noqa: E402

from oellm_autoexp.judges import JudgeClient, load_template  # noqa: E402


class Renderer:
    def chat(self, messages, tools=None):
        return [1] * 5

    def count(self, text):
        return len(text.split())


class GenClient:
    """Returns the given texts in request order (concurrency 1 keeps the item order)."""
    model, max_model_len = "gen", 4096

    def complete(self, ids, *, n, **kw):
        return {"samples": [{"text": self.next_text(), "finish_reason": "stop"} for _ in range(n)]}

    def __init__(self, texts):
        self.texts = list(texts)

    def next_text(self):
        return self.texts.pop(0)


def test_judged_task_pending_then_judged(tmp_path, mock_judge):
    data = tmp_path / "data"
    data.mkdir()
    recs = [{"id": f"ah2/{i}", "prompt": f"q{i}", "category": "hard_prompt" if i < 6 else "creative_writing",
             "baseline": "baseline answer"} for i in range(12)]
    (data / "arenahard_v2.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    texts = ["GOOD answer " * (1 + i) if i % 2 == 0 else "meh" for i in range(12)]
    texts[3] = "<think>never closed"
    runs = [runner.TaskRun(task="arenahard_v2", n=1, max_tokens=64, thinking=True)]
    out = tmp_path / "out"
    m = runner.run_suite(runs, str(data), out, GenClient(texts), Renderer(), concurrency_seqs=1)[0]
    assert m["score"] is None and m["judge_pending"] == 11  # the unclosed one is a loss, not pending
    mj = mock_judge()
    judge = runner.JudgeSpec(JudgeClient(mj.url), load_template("pairwise_arenahard_v2"))
    m = runner.run_suite(runs, str(data), out, None, None, grade_only=True, judge=judge)[0]
    # 6 GOOD answers vs a plain baseline: A>B both orders -> .75; 5 'meh' vs baseline: tie .5; 1 unclosed: 0
    assert m["judge_pending"] == 0 and len(mj.requests) == 22
    assert m["score"] == pytest.approx((6 * 0.75 + 5 * 0.5 + 0) / 12)
    assert m["swap_consistency"] == 1.0 and m["unscorable_losses"] == 1
    assert m["battle_win_rate"] == pytest.approx((12 + 0.5 * 10) / 22)
    assert m["lc_win_rate"] is not None and set(m["style_coefs"]) == {"length", "header", "list", "bold"}
    assert set(m["breakdown"]) == {"hard_prompt", "creative_writing"}
    summ = (out / "summary.md").read_text()
    assert "win rate" in summ and "LC" in summ
    runner.run_suite(runs, str(data), out, None, None, grade_only=True, judge=judge)
    assert len(mj.requests) == 22  # in-memory cache of the same client
