"""Smoke episodes of the three generated environments through OellmToolUseAgent
(config/posttrain/rl_envs/tool_envs.yaml -> WeightedMultiTask -> run_task_episode) with the fake
ChatML interface: a scripted policy that uses the tools solves every task (reward 1.0), the same
policy with a wrong answer / no fix scores 0.0."""

import asyncio
import json
from pathlib import Path

import pytest
import yaml

pytest.importorskip("megatron.rl.agent.api")
pytest.importorskip("torch")

from megatron.rl.agent.weighted_multi_task import WeightedMultiTask  # noqa: E402

from oellm_autoexp.rl.envs import data_analysis as D  # noqa: E402
from oellm_autoexp.rl.envs import repo_bugfix as R  # noqa: E402
from oellm_autoexp.rl.envs import web_multihop as W  # noqa: E402
from oellm_autoexp.rl.sandbox import Sandbox, SandboxConfig, SandboxUnavailable  # noqa: E402
from oellm_autoexp.rl.testing import FakeChatMLInterface  # noqa: E402

from ._envs_fixtures import EnvPolicy, make_store, wiki_pages  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config" / "posttrain" / "rl_envs" / "tool_envs.yaml"


def _has_sandbox():
    try:
        Sandbox(SandboxConfig())
        return True
    except SandboxUnavailable:
        return False


def _jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture(scope="module")
def env_tasks():
    web = W.generate(W.build_graph(wiki_pages()), 4, seed=0, hops=(2, 3))
    data = D.generate(4, seed=2, rows_levels=(40,), mess_levels=(2,))
    repos = {r.name: r for r in R.load_library()}
    bugs = R.generate(3, seed=0, two_bug_frac=0.34, repos=[repos["intervals"]], max_per_repo=3)
    return {"tool_web_multihop": web, "tool_data_analysis": data, "tool_repo_bugfix": bugs}


@pytest.fixture
def agents(env_tasks, tmp_path, monkeypatch):
    root = tmp_path / "rl_data"
    names = {"tool_web_multihop": "web_multihop", "tool_data_analysis": "data_analysis",
             "tool_repo_bugfix": "repo_bugfix"}
    for env, tasks in env_tasks.items():
        _jsonl(root / f"tool_envs/{names[env]}_train.jsonl", tasks)
        _jsonl(root / f"tool_envs/{names[env]}_val.jsonl", tasks[:1])
    make_store(root / "web/web.sqlite")
    monkeypatch.setenv("OELLM_RL_DATA", str(root))
    config = yaml.safe_load(CONFIG.read_text())
    for entry in config:
        args = entry["agent_args"]
        if "web_autostart" in args:  # in-process store instead of a per-node service
            args.pop("web_autostart")
            args["web_store"] = str(root / "web/web.sqlite")
        if "sandbox" in args:
            args["sandbox"]["workspace_root"] = str(tmp_path / "ws")
            if not _has_sandbox():
                args["sandbox"]["require"] = []
    wmt = WeightedMultiTask.from_config(config, parallel_generation_tasks=4)
    assert abs(sum(wmt.weights) - 1.0) < 1e-9
    return {a.env_id: a for a in wmt.agents}


def _run(agent, task, fail):
    policy = EnvPolicy([task], fail=fail)  # prompts may repeat across tasks (same report)
    ep = asyncio.run(agent.run_task_episode(task, FakeChatMLInterface(policy=policy), None))
    return ep, policy


@pytest.mark.parametrize("env", ["tool_web_multihop", "tool_data_analysis", "tool_repo_bugfix"])
def test_scripted_policy_solves_and_fails(env, agents):
    if env != "tool_web_multihop" and not _has_sandbox():
        pytest.skip("no isolating sandbox backend for the exec tools")
    agent = agents[env]
    tasks = agent.get_dataset().tasks
    assert tasks
    for task in tasks:
        ep, policy = _run(agent, task, fail=False)
        assert ep.reward == pytest.approx(1.0), (task["id"], ep.info, policy.seen_outputs[-3:])
        assert ep.info["tool_calls"] >= 2 and ep.info["invalid_calls"] == 0
        assert not any("rror" in o[:80] for o in policy.seen_outputs if "Traceback" in o)
        ep, _ = _run(agent, task, fail=True)
        assert ep.reward == pytest.approx(0.0), (task["id"], ep.info)
    if env == "tool_repo_bugfix":  # the visible run of the fixed repo printed the runner summary
        assert any(" passed, 0 failed" in o for o in policy.seen_outputs)
    if env == "tool_web_multihop":
        assert any(o.startswith("Title: ") for o in policy.seen_outputs)

