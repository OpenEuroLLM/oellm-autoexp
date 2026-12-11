"""Data-analysis task generator (rl/envs/data_analysis.py)."""

import csv
import io
import json
import random

import pytest

from oellm_autoexp.rl.envs import data_analysis as D
from oellm_autoexp.rl.envs import write_split
from oellm_autoexp.rl.rewards.env_answers import numeric_reward, short_answer_reward


def score(task, answer):
    fn = numeric_reward if task["verifier"]["type"] == "numeric" else short_answer_reward
    return fn(f"<answer>{answer}</answer>", task["verifier"])[0]


@pytest.mark.parametrize("family", list(D.FAMILIES))
@pytest.mark.parametrize("mess", [0, 1, 2])
def test_solver_on_messy_files_matches_clean_truth(family, mess):
    """Without the generation-time check, the README-rule solver run on the messy files must
    reproduce every answer computed from the clean records."""
    n = 0
    for i in range(25):
        t = D.make_task(random.Random(i), family, rows=random.Random(i).choice([40, 200]),
                        mess=mess, check=False)
        if t is None:
            continue
        n += 1
        got = D.run_solver(family, t["workspace"]["files"], t["question_spec"])
        assert score(t, got) == 1.0, (family, mess, t["question_spec"], got, t["answer"])
        assert score(t, "123456.78" if t["verifier"]["type"] == "numeric" else "nonsense") == 0.0
    assert n >= 15


def test_messy_values_present_at_level_two():
    t = D.make_task(random.Random(3), "sales", rows=400, mess=2, check=True) or \
        D.make_task(random.Random(4), "sales", rows=400, mess=2, check=True)
    text = t["workspace"]["files"]["sales.csv"]
    rows = list(csv.DictReader(io.StringIO(text)))
    assert any("/" in r["order_date"] for r in rows) and any("," in r["order_date"] for r in rows)
    assert any(r["unit_price"].startswith("$") for r in rows)
    assert any(not r["quantity"] for r in rows)
    assert len({r["order_id"] for r in rows}) < len(rows)  # duplicated exports
    assert "README.md" in t["workspace"]["files"]


def test_generate_mix_and_split(tmp_path):
    tasks = D.generate(24, seed=1, rows_levels=(40,))
    assert len(tasks) == 24
    assert {t["family"] for t in tasks} == set(D.FAMILIES)
    for t in tasks:
        assert t["tools"] == ["fs", "exec"] and t["answer"] not in t["prompt"].split("?")[-1]
        assert score(t, t["answer"]) == 1.0
    out = tmp_path / "data_analysis_train.jsonl"
    assert write_split(str(out), tasks, 0.25) == (18, 6)
    val = [json.loads(x) for x in (tmp_path / "data_analysis_val.jsonl").read_text().splitlines()]
    assert len(val) == 6


def test_solver_runs_as_script(tmp_path):
    """The scripted smoke policy runs SOLVERS[...] as `python3 solve.py '<spec>'` in the
    workspace; check the CLI entry point here."""
    import subprocess
    import sys

    t = D.generate(1, seed=5, families=["sensors"], rows_levels=(40,))[0]
    for name, text in t["workspace"]["files"].items():
        (tmp_path / name).write_text(text)
    (tmp_path / "solve.py").write_text(D.SOLVERS["sensors"])
    out = subprocess.run([sys.executable, "solve.py", json.dumps(t["question_spec"])],
                         cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    assert score(t, out.strip()) == 1.0
