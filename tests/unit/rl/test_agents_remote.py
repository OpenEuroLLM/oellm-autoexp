"""Agents with the remote sandbox service: the tool_use env config, Megatron-RL's grouped
rollout generator and the fake ChatML interface, but every workspace / fs / exec tool / workspace
verifier runs in a sandbox service (in a thread here; on the vLLM nodes in a real run). The
trainer side must never create a local workspace."""

import asyncio
import json

import pytest

pytest.importorskip("megatron.rl.agent.api")
pytest.importorskip("torch")

from megatron.rl.agent.registry import get_agent_class  # noqa: E402
from megatron.rl.agent.weighted_multi_task import WeightedMultiTask  # noqa: E402

from oellm_autoexp.rl.sandbox_service import (  # noqa: E402
    SandboxService,
    SandboxServiceUnavailable,
    serve_in_thread,
)
from oellm_autoexp.rl.testing import FakeChatMLInterface  # noqa: E402

from .test_agents import (  # noqa: E402,F401  (fixtures)
    SolverPolicy,
    _check_megatron_consumption,
    _collect,
    _has_sandbox,
    _jsonl,
    _load_env,
    data_root,
    tc,
)


@pytest.fixture
def service(tmp_path):
    cfg = {} if _has_sandbox() else {"require": []}
    svc = SandboxService(tmp_path / "svc_root", cfg, max_concurrency=4, token="tok")
    server, url = serve_in_thread(svc)
    yield svc, url
    server.shutdown()
    server.server_close()
    svc.close()


def _no_local_workspaces(tmp_path):
    local = tmp_path / "ws"  # OELLM_RL_WORKSPACE_ROOT of the data_root fixture
    return not local.exists() or not any(local.iterdir())


def test_tool_use_rollouts_remote(data_root, service, tmp_path, monkeypatch):
    svc, url = service
    monkeypatch.setenv("OELLM_RL_SANDBOX_ENDPOINTS", f"{url} tok")
    wmt = WeightedMultiTask.from_config(_load_env("tool_use.yaml", data_root),
                                        parallel_generation_tasks=4)
    groups = _collect(wmt, FakeChatMLInterface(policy=SolverPolicy()), num_groups=10)
    by_env = {}
    for g in groups:
        by_env.setdefault(g.rollouts[0].env_id, []).append(g)
    # SolverPolicy fails every second episode of a prompt; extra in-flight episodes of the
    # generator shift the parity, so only check that both outcomes happen remotely
    fs_rewards = {r.reward for g in by_env["tool_fs"] for r in g.rollouts}
    assert fs_rewards == {0.0, 1.0}, fs_rewards
    assert len(by_env["tool_fs"]) == 5
    stats = svc.stats()
    # one remote workspace per fs episode; web / mock-API episodes need none
    print(stats)
    assert stats["workspaces_created"] >= 10 and stats["workspaces"] == 0, stats
    assert stats["calls"] >= 10
    assert _no_local_workspaces(tmp_path)
    try:
        from megatron.rl import rl_utils as mod
    except Exception:  # needs python >= 3.12 (typing.override) and openai
        return
    _check_megatron_consumption(mod, groups, seq_len=32768)


def test_exec_and_command_verifier_remote(data_root, service, tmp_path):
    """bash tool + hidden-test command verifier, both on the server."""
    svc, url = service
    rows = [{"id": "e0", "prompt": "Make square.py print 49.", "tools": ["fs", "exec"],
             "workspace": {"files": {"square.py": "print(7)\n"}},
             "verifier": {"type": "command", "files": {"check.sh": "python3 square.py | grep -qx 49"},
                          "command": "bash check.sh"}}]
    _jsonl(data_root / "tool_use/exec.jsonl", rows)
    cls = get_agent_class("OellmToolUseAgent")
    agent = cls(tasks_path=str(data_root / "tool_use/exec.jsonl"), tools=["fs", "exec"],
                sandbox={"timeout_s": 10, **({} if _has_sandbox() else {"require": []})},
                sandbox_endpoints=f"{url} tok", max_k=2)

    def policy(conv, turn):
        if turn == 0:
            return tc("bash", command="sed -i 's/7)/7*7)/' square.py && python3 square.py")
        return "done"

    task = agent.get_dataset().sample()
    ep = asyncio.run(agent.run_task_episode(task, FakeChatMLInterface(policy=policy), None))
    assert ep.reward == 1.0, ep.info
    assert "49" in ep.trace.turns[0].results[0].content
    assert svc.stats()["workspaces"] == 0 and _no_local_workspaces(tmp_path)


def test_verifiable_code_reward_remote(data_root, service):
    svc, url = service
    cls = get_agent_class("OellmVerifiableAgent")
    code = cls(tasks_path=str(data_root / "code/train.jsonl"), sandbox={"timeout_s": 10},
               sandbox_endpoints=f"{url} tok")
    good = "<think>\nx\n</think>\n\n```python\ndef add(a, b):\n    return a + b\n```"
    task = code.get_dataset().sample()
    assert asyncio.run(code.get_reward(good, task, "stop")) == 1.0
    assert asyncio.run(code.get_reward(good.replace("+", "-"), task, "stop")) == 0.0
    assert svc.stats()["verifies"] == 2


def test_remote_unavailable_fails_loudly_or_falls_back(data_root, tmp_path):
    config = _load_env("tool_use.yaml", data_root)
    args = dict(config[0]["agent_args"])  # fs env
    cls = get_agent_class("OellmToolUseAgent")
    task = cls(**args).get_dataset().sample()
    dead = "http://127.0.0.1:9"  # discard port: nothing listens
    agent = cls(**args, sandbox_endpoints=dead)
    with pytest.raises(SandboxServiceUnavailable):
        asyncio.run(agent.run_task_episode(task, FakeChatMLInterface(policy=SolverPolicy()),
                                           None))
    agent = cls(**args, sandbox_endpoints=dead, sandbox_fallback_local=True)
    ep = asyncio.run(agent.run_task_episode(task, FakeChatMLInterface(policy=SolverPolicy()),
                                            None))
    assert ep.reward in (0.0, 1.0)
    assert json.dumps(ep.info)
