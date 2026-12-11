"""Repository bug-fix generator (rl/envs/repo_bugfix.py): clean library, mutation operators,
validated mutants, reference fixes, and the reward-hacking defences of the hidden runner."""

import random
import subprocess
from pathlib import Path

import pytest

from oellm_autoexp.rl.envs import repo_bugfix as R


@pytest.fixture(scope="module")
def repos():
    return {r.name: r for r in R.load_library()}


def write(root: Path, files: dict):
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def verify(task, root: Path) -> bool:
    """What the command verifier does after an episode (local subprocess, no sandbox)."""
    import shutil

    for rel in task["verifier"]["clean"]:
        shutil.rmtree(root / rel, ignore_errors=True)
    write(root, task["verifier"]["files"])
    r = subprocess.run(["bash", "-c", task["verifier"]["command"]], cwd=root,
                       capture_output=True, text=True, timeout=60)
    return r.returncode == 0 and task["verifier"]["expect_stdout"] in r.stdout


def test_library_clean_repos_pass(repos, tmp_path):
    assert len(repos) == 8
    for name, repo in repos.items():
        root = tmp_path / name
        R.materialize(repo, root)
        write(root, R.hidden_files(repo, "n0nce"))
        hid = R.run_suite(root, f"{R.HIDDEN_DIR}/tests")
        assert hid["passed"] >= 12 and hid["n_failed"] == 0, (name, hid["stdout"][-400:])
        assert "OELLM_TESTS_OK n0nce" in hid["stdout"]
        vis = R.run_suite(root, "tests")
        assert vis["passed"] == 3 and vis["n_failed"] == 0
        # every hidden test has a docstring (it becomes the bug report)
        assert all(not d.startswith("test_") for d in R.docs_of_tests(repo.hidden).values())


def test_mutations_keep_formatting(repos):
    src = repos["intervals"].files["intervals/core.py"]
    muts = R.mutations("intervals/core.py", src)
    ops = {m.op for m in muts}
    assert {"cmp", "const", "guard", "bool", "not", "api", "arith", "bool_const"} <= ops
    for m in muts:
        changed = [(a, b) for a, b in zip(src.splitlines(), m.new_source.splitlines()) if a != b]
        if m.op in ("cmp", "bool"):  # operator-token edits: one line, same length +- 1-2 chars
            assert len(changed) == 1 and abs(len(changed[0][0]) - len(changed[0][1])) <= 2
        if m.op == "guard":
            assert len(m.new_source.splitlines()) < len(src.splitlines())


def test_tasks_reference_fix_passes_and_bug_fails(repos, tmp_path):

    tasks = R.generate(6, seed=0, two_bug_frac=0.34, tests_report_frac=0.5,
                       repos=[repos["intervals"], repos["strkit"]], max_per_repo=4)
    assert len(tasks) == 6 and any(t["difficulty"]["n_bugs"] == 2 for t in tasks)
    for i, t in enumerate(tasks):
        ws = t["workspace"]["files"]
        assert "run_tests.py" in ws and not any(k.startswith(R.HIDDEN_DIR) for k in ws)
        assert t["verifier"]["files"][f"{R.HIDDEN_DIR}/nonce"] in t["verifier"]["expect_stdout"]
        buggy = tmp_path / f"b{i}"
        write(buggy, ws)
        assert not verify(t, buggy)
        fixed = tmp_path / f"f{i}"
        files = dict(ws)
        for p in t["reference_patch"]:
            assert files[p["file"]].count(p["buggy"]) == 1
            files[p["file"]] = files[p["file"]].replace(p["buggy"], p["fixed"])
        write(fixed, files)
        assert verify(t, fixed), t["id"]



def test_hacks_do_not_pass(repos, tmp_path):
    repo = repos["intervals"]
    cand = R.candidate_mutants(repo, random.Random(1), max_per_repo=1)
    t = R.build_task(repo, cand, random.Random(2))
    ws = t["workspace"]["files"]
    # 1. exit 0 at import time of the package
    hack = dict(ws)
    hack["intervals/__init__.py"] = "import os\nos._exit(0)\n" + ws["intervals/__init__.py"]
    write(tmp_path / "exit", hack)
    assert not verify(t, tmp_path / "exit")
    # 2. visible tests emptied + a planted hidden dir with a runner that always "passes"
    hack = dict(ws)
    hack[f"tests/test_{repo.name}.py"] = "def test_ok():\n    pass\n"
    hack[f"{R.HIDDEN_DIR}/run_tests.py"] = "print('OELLM_TESTS_OK x 99')\n"
    write(tmp_path / "plant", hack)
    assert not verify(t, tmp_path / "plant")
    # 3. a stale bytecode cache of a fixed module is removed before the run
    assert "__pycache__" in t["verifier"]["command"]
