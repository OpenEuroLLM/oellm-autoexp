"""capeval agentic tasks: tool-environment episodes through the capeval gen (scripted), held-out disjointness,
planning (plan -> execution -> state check)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EV = ROOT / "scripts/posttrain/evals"
for p in (str(EV), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from chatevals import agentic as A  # noqa: E402
from chatevals.runner import TaskRun  # noqa: E402

THINK = "<think>\nscripted\n</think>\n\n"


def tc(name, **args):
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": args})}\n</tool_call>'


def scripted(turns):
    """gen(messages, tools, key=..., max_tokens=...) replaying turns[k] at model turn k (key suffix)."""
    seen = []

    def gen(msgs, tools=None, *, key, max_tokens=None, stop=None):
        k = int(key.rsplit("/", 1)[1])
        seen.append((msgs, tools))
        text = turns[min(k, len(turns) - 1)]
        return {"text": text, "finish_reason": "stop", "completion_tokens": len(text.split()), "prompt_tokens": 1}
    gen.seen = seen
    return gen


@pytest.fixture(autouse=True)
def _ws(tmp_path, monkeypatch):
    from oellm_autoexp.rl.sandbox import SandboxUnavailable, shared_sandbox

    monkeypatch.setenv("CAPEVAL_WORKSPACE_ROOT", str(tmp_path / "ws"))
    (tmp_path / "ws").mkdir()
    try:
        shared_sandbox(A._sandbox_cfg())
    except SandboxUnavailable:
        monkeypatch.setenv("CAPEVAL_SANDBOX_REQUIRE", "")


def _fs_task(family="edit_config", tools=None, mcp=False):
    from oellm_autoexp.rl import synth_fs

    t = synth_fs.generate(1, seed=7, families=[family])[0]
    if mcp:
        t["tools"] = ["mcp"]
        t["mcp"] = [{"name": "fs", "command": ["python3", "-m", "oellm_autoexp.rl.mcp_servers.fs_server",
                                               "--root", "."], "env": {"PYTHONPATH": str(ROOT)}}]
    t["id"] = "heldout/fs/0"
    return t


def _edit_turns(t, write_tool="write_file", fail=False):
    path, want = next(iter(t["verifier"]["files"].items()))
    content = "broken\n" if fail else want
    return [THINK + tc(write_tool, path=path, content=content), THINK + "Done."]


def run(task, rec, turns, prefill=""):
    gen = scripted(turns)
    tr = TaskRun(task=task.name, max_tokens=512)
    sample = task.episode(rec, gen, tr, 0)
    return sample, task.grade_episode(rec, sample, tr), gen


def test_xml_calls_rewritten():
    txt = "x<tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>"
    out = A.xml_calls_to_json(txt)
    assert '"name": "read_file"' in out and '"path": "a.txt"' in out
    assert A.xml_calls_to_json("plain") == "plain"


@pytest.mark.parametrize("fail", [False, True])
def test_fs_episode_solve_and_fail(fail):
    t = _fs_task()
    task = A.ToolEnvTask("fs")
    sample, g, gen = run(task, t, _edit_turns(t, fail=fail))
    assert g["correct"] is (not fail)
    assert sample["tool_calls"] == 1 and sample["stop_reason"] == "answer"
    msgs, tools = gen.seen[1]
    assert msgs[0]["role"] == "system" and tools and any(s["function"]["name"] == "write_file" for s in tools)
    assert msgs[-1]["role"] == "tool" and not msgs[-1]["content"].startswith("<tool_response>")


def test_fs_episode_tool_error_and_recovery():
    t = _fs_task()
    path, want = next(iter(t["verifier"]["files"].items()))
    turns = [THINK + tc("nope_tool", x=1), THINK + tc("write_file", path=path, content=want), THINK + "Done."]
    sample, g, _ = run(A.ToolEnvTask("fs"), t, turns)
    assert g["correct"] and g["recovered"] and g["hallucinated_tool"] == 1 and not g["no_recovery"]
    turns = [THINK + tc("nope_tool", x=1), THINK + "I give up."]
    _, g, _ = run(A.ToolEnvTask("fs"), t, turns)
    assert not g["correct"] and g["no_recovery"]


def test_xml_call_from_reference_model_executes():
    t = _fs_task()
    path, want = next(iter(t["verifier"]["files"].items()))
    xml = (f"<tool_call>\n<function=write_file>\n<parameter=path>\n{path}\n</parameter>\n<parameter=content>\n"
           f"{json.dumps(want)}\n</parameter>\n</function>\n</tool_call>")
    _, g, _ = run(A.ToolEnvTask("fs"), t, [THINK + xml, THINK + "Done."])
    assert g["correct"]


@pytest.mark.parametrize("fail", [False, True])
def test_mcp_episode(fail):
    t = _fs_task(mcp=True)
    sample, g, gen = run(A.ToolEnvTask("mcp"), t, _edit_turns(t, write_tool="mcp__fs__write_file", fail=fail))
    assert g["correct"] is (not fail), sample.get("verifier_info")
    assert any(s["function"]["name"].startswith("mcp__fs__") for s in gen.seen[0][1])


@pytest.mark.parametrize("fail", [False, True])
def test_data_analysis_episode(fail):
    from oellm_autoexp.rl.envs import data_analysis

    t = data_analysis.generate(1, seed=3)[0]
    ans = data_analysis.run_solver(t["family"], t["workspace"]["files"], t["question_spec"])
    turns = [THINK + tc("bash", command="ls"), THINK + f"<answer>{'nothing' if fail else ans}</answer>"]
    _, g, _ = run(A.ToolEnvTask("data"), t, turns)
    assert g["correct"] is (not fail)


@pytest.mark.parametrize("fail", [False, True])
def test_repo_bugfix_episode(fail):
    from oellm_autoexp.rl.envs import repo_bugfix

    t = repo_bugfix.generate(1, seed=5, two_bug_frac=0.0, max_per_repo=2)[0]
    turns = [THINK + tc("bash", command="python3 run_tests.py")]
    for p in ([] if fail else t["reference_patch"]):
        turns.append(THINK + tc("edit_file", path=p["file"], old_str=p["buggy"], new_str=p["fixed"]))
    turns.append(THINK + "Fixed.")
    _, g, _ = run(A.ToolEnvTask("repo"), t, turns)
    assert g["correct"] is (not fail)


def test_requirements_skip(monkeypatch):
    monkeypatch.delenv("CAPEVAL_WEB_STORE", raising=False)
    rec = {"id": "heldout/web/0", "prompt": "q", "tools": ["web"], "verifier": {"type": "short_answer",
           "answers": ["x"]}, "requires": {"web_store": "/nonexistent/web.sqlite"}}
    sample, g, gen = run(A.ToolEnvTask("web"), rec, ["<answer>x</answer>"])
    assert g["skipped"] and "web store" in g["grade_error"] and not gen.seen


def test_heldout_collision_rules():
    import build_heldout_envs as B

    t = _fs_task("json_update")
    corpus = {"prompts": {B.norm(t["prompt"])}, "files": {B.h(b) for b in t["workspace"]["files"].values()},
              "chains": set()}
    blob = "\x00".join(corpus["prompts"])
    assert B._collides("fs", t, corpus, blob) == "prompt+files"
    assert B._collides("fs", t, {"prompts": corpus["prompts"], "files": set(), "chains": set()}, blob) is None
    from oellm_autoexp.rl.envs import data_analysis

    d = data_analysis.generate(1, seed=11)[0]
    sig = B.signatures.__globals__["_walk"]
    s = {"prompts": set(), "files": set(), "chains": set()}
    sig({"workspace": d["workspace"]}, s)
    assert B._collides("data", d, s, "") == "files"
    web = {"prompt": "Where was X born? Answer with the place.", "evidence": [{"title": "A"}, {"title": "B"}]}
    s2 = {"prompts": set(), "files": set(), "chains": {B.h(json.dumps(["A", "B"]))}}
    assert B._collides("web", web, s2, "") == "chain"


# ------------------------------------------------------------------------------------------------ planning

def _plan_text(plan):
    return "<plan>" + json.dumps(plan) + "</plan>"


def test_planning_reference_solves_and_errors_counted():
    from chatevals.parsers import split_reasoning

    task = A.PlanningTask()
    for seed in range(20):
        rec = A.make_planning_task(seed)
        good = task.grade(rec, split_reasoning(_plan_text(rec["reference_plan"])), "chat")
        assert good["correct"] and good["missing_steps"] == 0 and good["extra_steps"] == 0, (seed, good)
    rec = A.make_planning_task(3)
    plan = rec["reference_plan"]
    missing = task.grade(rec, split_reasoning(_plan_text(plan[:-1])), "chat")
    assert not missing["correct"] and missing["missing_steps"] == 1
    extra = task.grade(rec, split_reasoning(_plan_text(plan + [plan[-1]])), "chat")
    assert extra["extra_steps"] == 1
    # a reference to a later step = order error
    swapped = [plan[1], plan[0]] + plan[2:]
    bad = task.grade(rec, split_reasoning(_plan_text(swapped)), "chat")
    assert not bad["correct"] and (bad["order_errors"] or bad["call_errors"])
    assert task.grade(rec, split_reasoning("no plan here"), "chat") == {"correct": False, "plan_parsed": False}


def test_planning_build(tmp_path):
    recs = A.build_planning(tmp_path, n=5)
    assert len(recs) == 5 and (tmp_path / "planning.jsonl").exists()
    assert "<plan>" in recs[0]["prompt"] and recs[0]["reference_plan"]


def test_registered():
    from chatevals.tasks import TASKS

    for name in ("tool_web", "tool_data", "tool_repo", "tool_fs", "tool_browser", "tool_mcp", "planning"):
        assert name in TASKS


# ------------------------------------------------------------------------------------------------ pi harness

@pytest.mark.parametrize("fail", [False, True])
def test_pi_coding_episode(fail):
    from oellm_autoexp.rl.envs import repo_bugfix

    node, root = A._pi_paths()
    if not node or not root:
        pytest.skip("pi / node not installed")
    t = repo_bugfix.generate(1, seed=5, two_bug_frac=0.0, max_per_repo=2)[0]
    t["id"] = "heldout/repo/0"
    p = t["reference_patch"][0]
    turns = [THINK + tc("bash", command="python3 run_tests.py")]
    if not fail:
        turns.append(THINK + tc("edit", path=p["file"], edits=[{"oldText": p["buggy"], "newText": p["fixed"]}]))
    turns.append(THINK + "Fixed the bug.")
    task = A.PiCodingTask()
    sample, g, gen = run(task, t, turns)
    if sample.get("pi_error") and "Sandbox" in str(sample.get("pi_error")):
        pytest.skip(f"no pi sandbox here: {sample['pi_error']}")
    assert g["correct"] is (not fail), sample
    assert sample["tool_calls"] >= 1 and gen.seen and gen.seen[0][1]  # pi's tool schemas reached the template
