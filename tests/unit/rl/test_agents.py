"""Agents end-to-end on CPU through Megatron-RL: registry -> WeightedMultiTask.from_config(yaml)
-> GroupedRolloutGenerator.get_grouped_rollouts with the fake ChatML interface -> Megatron's
own rollout consumers (calculate_grpo_advantages, compute_group_stats, prepare_trajectories,
align_unpacked_inference_logprobs)."""

import asyncio
import json
import sys
import types
from pathlib import Path

import pytest
import yaml

pytest.importorskip("megatron.rl.agent.api")
torch = pytest.importorskip("torch")

from megatron.rl.agent.api import GroupedRolloutRequest, TokenRollout  # noqa: E402
from megatron.rl.agent.registry import get_agent_class  # noqa: E402
from megatron.rl.agent.weighted_multi_task import WeightedMultiTask  # noqa: E402
from megatron.rl.inference.api import LLMChatMessage  # noqa: E402

from oellm_autoexp.rl.sandbox import Sandbox, SandboxConfig, SandboxUnavailable  # noqa: E402
from oellm_autoexp.rl.testing import FakeChatMLInterface, ToyTokenizer  # noqa: E402
from oellm_autoexp.rl.web.store import Page, PageStore  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ENV_DIR = ROOT / "config" / "posttrain" / "rl_envs"


def _has_sandbox():
    try:
        Sandbox(SandboxConfig())
        return True
    except SandboxUnavailable:
        return False


def tc(name, **args):
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": args})}\n</tool_call>'


def _jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "rl_data"
    math_rows = [{"id": f"m{i}", "problem": f"What is {i}+3?", "answer": str(i + 3)} for i in range(4)]
    _jsonl(root / "math/train.jsonl", math_rows)
    _jsonl(root / "math/val.jsonl", math_rows[:2])
    _jsonl(root / "code/train.jsonl", [{"id": "c0", "prompt": "Write add(a, b).",
                                        "verifier": {"type": "code", "mode": "assert",
                                                     "tests": "assert add(2, 2) == 4"}}])
    _jsonl(root / "code/val.jsonl", [{"id": "c0", "prompt": "Write add(a, b).",
                                      "verifier": {"type": "code", "tests": "assert add(1, 1) == 2"}}])
    _jsonl(root / "if/train.jsonl", [{"id": "i0", "prompt": "Say hi in lowercase.",
                                      "verifier": {"type": "ifeval",
                                                   "constraints": [{"type": "all_lowercase"}]}}])
    _jsonl(root / "qa/train.jsonl", [{"id": "q0", "prompt": "Passage: ... Who? ",
                                      "verifier": {"type": "qa", "answers": []}}])
    fs_rows = [{"id": "fs0", "prompt": "Create out.txt containing hello, then say done.",
                "tools": ["fs"], "workspace": {"files": {"README": "x"}},
                "verifier": {"type": "fs_state", "files": {"out.txt": "hello"}}}]
    _jsonl(root / "tool_use/synth_fs_train.jsonl", fs_rows)
    _jsonl(root / "tool_use/synth_fs_val.jsonl", fs_rows)
    qa_rows = [{"id": "w0", "prompt": "In which city was Marie Curie born? Use the web.",
                "verifier": {"type": "answer", "exact": ["Warsaw"]}}]
    _jsonl(root / "tool_use/search_qa_train.jsonl", qa_rows)
    _jsonl(root / "tool_use/search_qa_val.jsonl", qa_rows)
    api_rows = [{"id": "a0", "prompt": "What is the status of order A17?",
                 "mock_api": {"tools": [{"name": "get_order", "description": "Look up an order",
                                         "parameters": {"type": "object",
                                                        "properties": {"order_id": {"type": "string"}},
                                                        "required": ["order_id"]},
                                         "responses": [{"match": {"order_id": "A17"},
                                                        "response": {"status": "shipped"}}]}]},
                 "verifier": {"type": "composite", "require_all": True, "parts": [
                     {"type": "calls", "required": [{"name": "get_order",
                                                     "arguments": {"order_id": "A17"}}]},
                     {"type": "answer", "exact": ["shipped"]}]}}]
    _jsonl(root / "tool_use/mock_api_train.jsonl", api_rows)
    _jsonl(root / "tool_use/mock_api_val.jsonl", api_rows)
    store = PageStore(root / "web/web.sqlite")
    store.put(Page(url="https://en.wikipedia.org/wiki/Marie_Curie", title="Marie Curie",
                   text="Marie Curie was born in Warsaw in 1867. Nobel Prize in Physics."))
    store.put(Page(url="https://en.wikipedia.org/wiki/Warsaw", title="Warsaw",
                   text="Warsaw is the capital of Poland."))
    store.close()
    monkeypatch.setenv("OELLM_RL_DATA", str(root))
    monkeypatch.setenv("OELLM_RL_WORKSPACE_ROOT", str(tmp_path / "ws"))
    return root


class SolverPolicy:
    """Scripted policy: solves each task, but fails every second episode of a task so that
    groups have reward variance (non-zero GRPO advantages)."""

    def __init__(self):
        self.episodes: dict[str, int] = {}

    def __call__(self, conv, turn):
        user = next(m.content for m in conv if m.role == "user")
        if turn == 0:  # decide once per episode; later turns read it back from the history
            self.episodes[user] = self.episodes.get(user, 0) + 1
            fail = self.episodes[user] % 2 == 0
        else:
            fail = "attempt B" in next(m.content for m in conv if m.role == "assistant")
        think = f"<think>\nattempt {'B' if fail else 'A'}\n</think>\n\n"
        if user.startswith("What is") and "+3" in user:
            n = int(user.split()[2].split("+")[0]) + 3
            return think + f"The answer is \\boxed{{{n + int(fail)}}}."
        if user.startswith("Create out.txt"):
            if turn == 0:
                return think + tc("write_file", path="out.txt", content="hullo" if fail else "hello")
            return think + "done"
        if user.startswith("In which city"):
            if turn == 0:
                return think + tc("web_search", query="Marie Curie born")
            if turn == 1:
                return think + tc("web_fetch", url="https://en.wikipedia.org/wiki/Marie_Curie")
            return think + ("<answer>Paris</answer>" if fail else "<answer>Warsaw</answer>")
        if user.startswith("What is the status"):
            if turn == 0:
                return think + ('<tool_call>\n{"name": "get_order", "arguments": {"order_id": "A17"}\n'
                                if fail else tc("get_order", order_id="A17"))
            return think + "<answer>shipped</answer>"
        if user.startswith("Write add"):
            op = "-" if fail else "+"
            return think + f"```python\ndef add(a, b):\n    return a {op} b\n```"
        return think + ("Hi there" if fail else "hi there")


class MegatronToyTokenizer(ToyTokenizer):
    library = "toy"
    vocab_size = 259


def _load_env(name: str, data_root: Path) -> list[dict]:
    config = yaml.safe_load((ENV_DIR / name).read_text())
    for entry in config:
        args = entry["agent_args"]
        if "web_autostart" in args:  # tests use the store in-process instead of a service
            args.pop("web_autostart")
            args["web_store"] = str(data_root / "web/web.sqlite")
        if "sandbox" in args and not _has_sandbox():
            args["sandbox"]["require"] = []
        if "max_k" not in args:
            args["max_k"] = 2
    return config


def _collect(agent, iface, num_groups, per_group=2):
    async def main():
        req = GroupedRolloutRequest(num_groups=num_groups, rollouts_per_group=per_group,
                                    inference_interface=iface, submission_granularity="B",
                                    consumption_granularity="B")
        return [g async for g in agent.get_grouped_rollouts(req)]

    return asyncio.run(main())


@pytest.fixture(scope="module")
def rl_utils():
    try:
        import openai  # noqa: F401
    except ImportError:  # only megatron.rl.inference.megatron needs it at import time
        stub = types.ModuleType("openai")
        stub.AsyncOpenAI = stub.DefaultAioHttpClient = object
        sys.modules["openai"] = stub
    try:
        from megatron.rl import rl_utils as mod
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"megatron.rl.rl_utils not importable on CPU: {exc!r}")
    return mod


def test_registry_resolves_our_agents():
    from oellm_autoexp.rl import agents

    assert get_agent_class("OellmMathAgent") is agents.OellmMathAgent
    assert get_agent_class("OellmVerifiableAgent") is agents.OellmVerifiableAgent
    assert get_agent_class("OellmToolUseAgent") is agents.OellmToolUseAgent


@pytest.mark.parametrize("name", ["math.yaml", "tool_use.yaml", "mix_v0.yaml"])
def test_env_configs_load(name, data_root):
    wmt = WeightedMultiTask.from_config(_load_env(name, data_root), parallel_generation_tasks=8)
    assert wmt.agents and abs(sum(wmt.weights) - 1.0) < 1e-9


def _check_megatron_consumption(rl_utils, groups, seq_len=4096):
    tok = MegatronToyTokenizer()
    stats = rl_utils.compute_group_stats([g.rollouts for g in groups], tok, seq_len)
    assert len(stats.advantages) == sum(len(r.trajectory) for g in groups for r in g.rollouts)
    rollout_turns = [(r, k) for g in groups for r in g.rollouts for k in range(len(r.trajectory))]
    trajs, masks, inf_lps = rl_utils.prepare_trajectories(rollout_turns, tok, seq_len, False)
    old = torch.zeros(trajs.shape[0], trajs.shape[1] - 1)
    aligned = rl_utils.align_unpacked_inference_logprobs(inf_lps, old, masks, types.SimpleNamespace())
    # the logprob that predicts token p sits at index p - 1; the fake's value is -1e-3 * p
    rows, cols = masks.nonzero(as_tuple=True)
    expected = -1e-3 * cols.float()
    assert torch.allclose(aligned[rows, cols - 1], expected, atol=1e-6)
    # nothing outside the generated spans is trained
    for (rollout, k), mask in zip(rollout_turns, masks):
        gen = [t for t, m in zip(rollout.trajectory[k], mask.tolist()) if m]
        text = tok.decode(gen)
        assert "<tool_response>" not in text and "<|im_start|>" not in text
        assert text.endswith("<|im_end|>")
    return stats


def test_math_agent_grouped_rollouts(data_root, rl_utils):
    wmt = WeightedMultiTask.from_config(_load_env("math.yaml", data_root), parallel_generation_tasks=4)
    iface = FakeChatMLInterface(policy=SolverPolicy())
    groups = _collect(wmt, iface, num_groups=4)
    assert len(groups) == 4
    for g in groups:
        assert all(isinstance(r, TokenRollout) and len(r.trajectory) == 1 for r in g.rollouts)
        assert sorted(r.reward for r in g.rollouts) == [0.0, 1.0]
        assert g.rollouts[0].env_id == "math"
    prompt = iface.requests[0].prompt
    assert [m.role for m in prompt] == ["system", "user"]
    assert "\\boxed{}" in prompt[1].content
    stats = _check_megatron_consumption(rl_utils, groups)
    assert all(abs(a) > 0.5 for a in stats.advantages)


def test_tool_use_agents_grouped_rollouts(data_root, rl_utils):
    if not _has_sandbox():
        pytest.skip("no isolating sandbox backend for the exec tools")
    wmt = WeightedMultiTask.from_config(_load_env("tool_use.yaml", data_root),
                                        parallel_generation_tasks=4)
    iface = FakeChatMLInterface(policy=SolverPolicy())
    groups = _collect(wmt, iface, num_groups=10)  # 5 fs / 3 web / 2 mock api
    by_env = {}
    for g in groups:
        by_env.setdefault(g.rollouts[0].env_id, []).append(g)
        rewards = sorted(r.reward for r in g.rollouts)
        assert rewards[-1] == 1.0 and rewards[0] < 1.0, (g.rollouts[0].env_id, rewards)
    assert {k: len(v) for k, v in by_env.items()} == {"tool_fs": 5, "tool_search_qa": 3,
                                                      "tool_mock_api": 2}
    web = by_env["tool_search_qa"][0].rollouts[0]
    assert len(web.trajectory) == 3 and len(web.policy_epoch) == 3
    # the failing mock-api episode made an unterminated call -> invalid-call penalty
    api_rewards = sorted(r.reward for g in by_env["tool_mock_api"] for r in g.rollouts)
    assert api_rewards[0] == pytest.approx(-0.05)
    _check_megatron_consumption(rl_utils, groups, seq_len=32768)
    # rendered prompt of a later turn: system + tools, tool turns, generation prompt
    req = next(r for r in iface.requests if any(m.role == "tool" for m in r.prompt))
    assert req.prompt[0].role == "system" and "<tools>\n" in req.prompt[0].content
    assert all(m.content.startswith("<tool_response>\n") for m in req.prompt if m.role == "tool")


def test_tool_use_merged_rollout_mode(data_root, rl_utils):
    config = _load_env("tool_use.yaml", data_root)
    web_args = config[1]["agent_args"]
    web_args["episode"]["rollout_mode"] = "merged"
    agent = get_agent_class("OellmToolUseAgent")(**web_args)
    groups = _collect(agent, FakeChatMLInterface(policy=SolverPolicy()), num_groups=1)
    r = groups[0].rollouts[0]
    assert len(r.trajectory) == 1 and sum(r.generation_mask[0]) > 0
    assert len(r.logprobs[0]) == len(r.trajectory[0]) - r.generation_mask[0].index(True)


def test_tool_use_evaluation(data_root):
    config = _load_env("tool_use.yaml", data_root)
    agent = get_agent_class("OellmToolUseAgent")(**config[2]["agent_args"])  # mock api env
    from megatron.rl.agent.api import EvaluationRequest

    resp = asyncio.run(agent.run_evaluation(EvaluationRequest(
        inference_interface=FakeChatMLInterface(policy=SolverPolicy()), num_prompts=1,
        validation=True)))
    result = resp.results[0]
    assert len(result.reward) == 2 and set(result.reward) <= {1.0, -0.05}
    assert isinstance(result.greedy_response, LLMChatMessage)


def test_verifiable_agent_code_and_qa(data_root):
    if not _has_sandbox():
        pytest.skip("no isolating sandbox backend")
    cls = get_agent_class("OellmVerifiableAgent")
    code = cls(tasks_path=str(data_root / "code/train.jsonl"), sandbox={"timeout_s": 10})
    good = "<think>\nx\n</think>\n\n```python\ndef add(a, b):\n    return a + b\n```"
    task = code.get_dataset().sample()
    assert asyncio.run(code.get_reward(good, task, "stop")) == 1.0
    assert asyncio.run(code.get_reward(good.replace("+", "*"), task, "stop")) == 1.0  # 2*2 == 4
    assert asyncio.run(code.get_reward(good.replace("+", "-"), task, "stop")) == 0.0
    assert asyncio.run(code.get_reward(good, task, "length")) == 0.0
    qa = cls(tasks_path=str(data_root / "qa/train.jsonl"))
    t = qa.get_dataset().sample()
    assert asyncio.run(qa.get_reward("<think>\nhmm\n</think>\n\n<answer>unanswerable</answer>",
                                     t, "stop")) == 1.0
    assert asyncio.run(qa.get_reward("<think>\nhmm\n</think>\n\nBob", t, "stop")) == 0.0


def test_tool_use_exact_token_budget_with_tokenizer(data_root, monkeypatch):
    import os

    tok = os.path.expanduser("~/.cache/oellm/tokenizers/tokenizer-256k-agent")
    config = _load_env("tool_use.yaml", data_root)
    agent = get_agent_class("OellmToolUseAgent")(**config[2]["agent_args"])
    assert agent._runner.count_tokens is None  # $OELLM_RL_TOKENIZER unset -> estimate
    if not os.path.exists(os.path.join(tok, "tokenizer.json")):
        pytest.skip("tokenizer-256k-agent not available")
    monkeypatch.setenv("OELLM_RL_TOKENIZER", tok)
    agent = get_agent_class("OellmToolUseAgent")(**config[2]["agent_args"])
    assert 0 < agent._runner.count_tokens("<tool_response>\nhello world\n</tool_response>") < 20


def test_verifiable_rollout_carries_info_budget_and_infra_error(data_root, monkeypatch):
    from oellm_autoexp.rl import agents
    from oellm_autoexp.rl.sandbox_service import SandboxServiceUnavailable

    rows = [{"id": "m0", "problem": "What is 1+3?", "answer": "4", "length_budget": 512}]
    _jsonl(data_root / "math/budget.jsonl", rows)
    agent = get_agent_class("OellmMathAgent")(tasks_path=str(data_root / "math/budget.jsonl"))
    groups = _collect(agent, FakeChatMLInterface(policy=SolverPolicy()), num_groups=1)
    for r in groups[0].rollouts:
        assert r.length_budget == 512 and r.infra_error is None
        assert isinstance(r.verifier_info, dict)
    # the reward is computed once per rollout (no second verifier run)
    calls = []
    orig = agents.OellmVerifiableAgent.score

    async def counting(self, *a, **k):
        calls.append(1)
        return await orig(self, *a, **k)

    monkeypatch.setattr(agents.OellmVerifiableAgent, "score", counting)
    _collect(agent, FakeChatMLInterface(policy=SolverPolicy()), num_groups=1)
    assert len(calls) == 2  # one per rollout of the group (K = 2)

    async def unavailable(*a, **k):
        raise SandboxServiceUnavailable("no server")

    code = get_agent_class("OellmVerifiableAgent")(tasks_path=str(data_root / "code/train.jsonl"))
    monkeypatch.setattr(code, "_pool", lambda: types.SimpleNamespace(verify=unavailable))
    reward, info = asyncio.run(code.score("```python\nx=1\n```", code.get_dataset().sample(), "stop"))
    assert reward == 0.0 and "SandboxServiceUnavailable" in info["infra_error"]
