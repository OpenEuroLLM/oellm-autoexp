import asyncio
import json

import pytest

from oellm_autoexp.rl.rewards import compute_reward
from oellm_autoexp.rl.sandbox import Sandbox, SandboxConfig, SandboxUnavailable, Workspace
from oellm_autoexp.rl.synth_fs import FAMILIES, generate, main
from oellm_autoexp.rl.tasks import TaskSet


def test_taskset_cycles_deterministically(tmp_path, monkeypatch):
    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps({"prompt": f"p{i}"}) + "\n" for i in range(5)))
    monkeypatch.setenv("RANK", "0")
    a, b = TaskSet(str(path), seed=3), TaskSet(str(path), seed=3)
    seq_a = [a.sample()["prompt"] for _ in range(10)]
    assert seq_a == [b.sample()["prompt"] for _ in range(10)]
    assert sorted(seq_a[:5]) == [f"p{i}" for i in range(5)]  # epoch covers every task once
    monkeypatch.setenv("RANK", "1")
    c = TaskSet(str(path), seed=3)
    assert [c.sample()["prompt"] for _ in range(5)] != seq_a[:5]
    assert a.tasks[0]["problem_id"] == "t.jsonl:1"
    monkeypatch.setenv("OELLM_TEST_DIR", str(tmp_path))
    assert len(TaskSet("$OELLM_TEST_DIR/*.jsonl")) == 5
    with pytest.raises(FileNotFoundError):
        TaskSet(str(tmp_path / "missing.jsonl"))


def test_synth_fs_tasks_valid_and_not_trivially_solved(tmp_path):
    try:
        box = Sandbox(SandboxConfig(timeout_s=10))
    except SandboxUnavailable:
        box = None
    out = tmp_path / "fs.jsonl"
    assert main(["--n", str(2 * len(FAMILIES)), "--seed", "1", "--out", str(out)]) == 0
    tasks = TaskSet(str(out), shuffle=False).tasks
    assert {t["family"] for t in tasks} == set(FAMILIES)
    assert len({t["id"] for t in tasks}) == len(tasks)
    for task in tasks:
        spec = task["verifier"]
        needs_box = "command" in json.dumps(spec)
        if needs_box and box is None:
            continue
        with Workspace.create(tmp_path / "ws", files=task["workspace"]["files"]) as ws:
            reward, _ = asyncio.run(compute_reward(spec, visible="", workspace=ws, sandbox=box))
        assert reward == 0.0, task["id"]
    assert generate(5, seed=7) == generate(5, seed=7)


def _solve(task, ws):
    """Reference solutions derived from the instruction text (not from the verifier)."""
    import re
    import shutil

    p = task["prompt"]
    fam = task["family"]
    if fam == "move_file":
        src, dst = re.match(r"Move (\S+) to (\S+) ", p).groups()
        (ws.root / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(ws.root / src, ws.root / dst)
    elif fam == "edit_config":
        key, val = re.match(r"In settings/app.ini set (\w+) to (\d+)\.", p).groups()
        f = ws.root / "settings/app.ini"
        f.write_text(re.sub(rf"^{key} = \d+$", f"{key} = {val}", f.read_text(), flags=re.M))
    elif fam == "fix_bug":
        f = ws.root / "calc.py"
        src = f.read_text()
        op = re.search(r'"""Return a (\S) b\."""', src).group(1)
        f.write_text(re.sub(r"return a \S b\n", f"return a {op} b\n", src))
    elif fam == "csv_total":
        who = re.search(r"name is (\w+),", p).group(1)
        rows = (ws.root / "data/sales.csv").read_text().splitlines()[1:]
        total = sum(int(r.split(",")[1]) for r in rows if r.split(",")[0] == who)
        (ws.root / "report").mkdir()
        (ws.root / "report/total.txt").write_text(f"{total}\n")
    else:
        return False
    return True


def test_synth_fs_reference_solutions_pass(tmp_path):
    try:
        box = Sandbox(SandboxConfig(timeout_s=10))
    except SandboxUnavailable:
        pytest.skip("no isolating sandbox backend")
    solved = 0
    for task in generate(4 * len(FAMILIES), seed=2):
        with Workspace.create(tmp_path / "ws", files=task["workspace"]["files"]) as ws:
            if not _solve(task, ws):
                continue
            reward, info = asyncio.run(compute_reward(task["verifier"], visible="",
                                                      workspace=ws, sandbox=box))
        assert reward == 1.0, (task["id"], info)
        solved += 1
    assert solved == 16
