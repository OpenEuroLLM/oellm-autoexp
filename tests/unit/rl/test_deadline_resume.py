"""Multi-turn tool episodes across the collection deadline (docs/nucleus_hybrid_posttraining/rl_algorithms.md §9).

A fake ChatML interface with the deadline surface of ``vllm_remote`` (cut_now / reset_cut /
deadline_passed, resume_from, ignore_deadline) drives Megatron-RL's adaptive collection with a math
agent and a tool agent: the math slots reach the deadline while the tool episodes are mid-turn.
Per environment (``deadline`` agent arg): ``resume`` carries the cut episodes (conversation, turns,
token ids / logprobs / policy epochs, tool state, workspace) into the next collection -- also through
an RL-checkpoint pickle round trip and with the workspace on the remote sandbox service (pinned past
its idle TTL); ``exempt`` never cuts them; ``mask`` drops them and frees their workspaces.
"""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("megatron.rl.agent.api")
pytest.importorskip("torch")

from megatron.rl import rl_state  # noqa: E402
from megatron.rl.agent.adaptive_sampling import AdaptiveSamplingConfig  # noqa: E402
from megatron.rl.agent.api import GroupedRolloutRequest  # noqa: E402
from megatron.rl.agent.weighted_multi_task import WeightedMultiTask  # noqa: E402
from megatron.rl.inference.api import InferenceResponse, LLMChatMessage  # noqa: E402

from oellm_autoexp.rl.episode import EpisodeRunner, rollout_fields  # noqa: E402
from oellm_autoexp.rl.sandbox_service import SandboxService, serve_in_thread  # noqa: E402
from oellm_autoexp.rl.testing import FakeChatMLInterface, _generate  # noqa: E402
from oellm_autoexp.rl.tools import ToolContext, build_toolset  # noqa: E402

from .test_agents import _has_sandbox, _jsonl, tc  # noqa: E402

K = 2  # rollouts per group
FS_PROMPT = "SLOW: Create out.txt containing hello, then say done."


def policy(conv, turn):
    """Always solves: math -> boxed answer; fs task -> write_file, then 'done'."""
    user = next(m.content for m in conv if m.role == "user")
    if user.startswith("What is"):
        n = int(user.split()[2].split("+")[0]) + 3
        return f"<think>\nadd\n</think>\n\nThe answer is \\boxed{{{n}}}."
    if turn == 0:
        return "<think>\nwrite it\n</think>\n\n" + tc("write_file", path="out.txt", content="hello")
    return "<think>\nok\n</think>\n\ndone"


class DeadlineFake(FakeChatMLInterface):
    """FakeChatMLInterface + the deadline of vllm_remote. A cut keeps the first half of the turn's
    generated tokens (finish_reason "deadline"); ``resume_from`` continues it under the current
    epoch. With ``hold``, fresh turns of 'SLOW' tasks wait for the deadline (so the math slots
    always finish first)."""

    cut: bool = False
    hold: bool = False
    gate: Any = None

    def cut_now(self):
        self.cut = True
        if self.gate is not None:
            self.gate.set()

    def reset_cut(self):
        self.cut = False
        self.gate = None

    def deadline_passed(self):
        return self.cut

    async def base_generate(self, request):
        self.requests.append(request)
        exempt = bool(getattr(request, "ignore_deadline", False))
        resume = getattr(request, "resume_from", None)
        f = _generate(self.policy, self.tokenizer, request, self.epoch)
        text = f.pop("text")
        if resume is not None:  # the rest of the cut turn, under the current weights
            assert f["token_ids"][: len(resume.token_ids)] == list(resume.token_ids)
            n_part = len(resume.token_ids) - resume.prompt_length
            f["logprobs"] = list(resume.logprobs) + f["logprobs"][n_part:]
            epochs = [tuple(e) for e in resume.policy_epoch] + [(n_part, self.epoch)]
            f["policy_epoch"] = f["kv_cache_epoch"] = epochs
            return InferenceResponse(response=LLMChatMessage(role="assistant", content=text), **f)
        prompt_text = "".join(m.content for m in request.prompt)
        if self.hold and "SLOW" in prompt_text and not exempt and not self.cut:
            if self.gate is None:
                self.gate = asyncio.Event()
            await self.gate.wait()
        if self.cut and not exempt:
            p = f["prompt_length"]
            keep = max(1, (len(f["token_ids"]) - p) // 2)
            f["token_ids"] = f["token_ids"][: p + keep]
            f["logprobs"] = f["logprobs"][:keep]
            f["finish_reason"] = "deadline"
            text = self.tokenizer.decode(f["token_ids"][p:])
        return InferenceResponse(response=LLMChatMessage(role="assistant", content=text), **f)


@pytest.fixture
def rl_root(tmp_path, monkeypatch):
    root = tmp_path / "rl_data"
    _jsonl(root / "math.jsonl", [{"id": f"m{i}", "problem": f"What is {i}+3?", "answer": str(i + 3)}
                                 for i in range(4)])
    _jsonl(root / "fs.jsonl", [{"id": "fs0", "prompt": FS_PROMPT, "tools": ["fs"],
                                "workspace": {"files": {"README": "x"}},
                                "verifier": {"type": "fs_state", "files": {"out.txt": "hello"}}}])
    monkeypatch.setenv("OELLM_RL_WORKSPACE_ROOT", str(tmp_path / "ws"))
    return root


def _env(root, tmp_path, **tool_args):
    sandbox = {"workspace_root": str(tmp_path / "ws")}
    if not _has_sandbox():
        sandbox["require"] = []
    return [
        {"agent_type": "OellmMathAgent", "weight": 0.5,
         "agent_args": {"env_id": "math", "tasks_path": str(root / "math.jsonl")}},
        {"agent_type": "OellmToolUseAgent", "weight": 0.5,
         "agent_args": {"env_id": "tool_fs", "tasks_path": str(root / "fs.jsonl"), "tools": ["fs"],
                        "episode": {"max_turns": 4}, "sandbox": sandbox, **tool_args}},
    ]


def _collect(wmt, iface, cfg, num_groups=4):
    async def main():
        req = GroupedRolloutRequest(num_groups=num_groups, rollouts_per_group=K,
                                    inference_interface=iface, adaptive=cfg)
        return [g async for g in wmt.get_grouped_rollouts(req)]

    return asyncio.run(main())


CUT = AdaptiveSamplingConfig(deadline_frac=1.0, deadline_carry=True, max_draws_per_group=1)
NO_CUT = AdaptiveSamplingConfig(filter_same_reward=True, deadline_carry=True, max_draws_per_group=1)


def _by_env(groups):
    out = {}
    for g in groups:
        if len(g):
            out.setdefault(g.rollouts[0].env_id, []).append(g)
    return out


def _local_workspaces(tmp_path):
    ws = tmp_path / "ws"
    return sorted(p.name for p in ws.iterdir()) if ws.exists() else []


def _check_resumed_rollouts(tool_groups):
    assert len(tool_groups) == 2
    for g in tool_groups:
        assert len(g) == K
        for r in g.rollouts:
            assert r.reward == pytest.approx(1.0), r.verifier_info
            assert len(r.trajectory) == 2  # write_file turn + answer turn, one row per turn
            # turn 0 was cut in collection 1 (epoch 0) and finished in collection 2 (epoch 1)
            assert r.policy_epoch[0][0] == (0, 0) and r.policy_epoch[0][1][1] == 1
            assert r.policy_epoch[1] == [(0, 1)]
            for ids, lps, mask in zip(r.trajectory, r.logprobs, r.generation_mask):
                p = mask.index(True)
                # the fake's logprob of position q is -1e-3 * q: contiguous across the cut
                assert lps == pytest.approx([-1e-3 * q for q in range(p, len(ids))])


def test_tool_episodes_resume_across_deadline(rl_root, tmp_path):
    wmt = WeightedMultiTask.from_config(_env(rl_root, tmp_path), parallel_generation_tasks=8)
    iface = DeadlineFake(policy=policy, hold=True)
    g1 = _collect(wmt, iface, CUT)
    by_env = _by_env(g1)
    math, tool = wmt.agents
    assert len(by_env.get("math", [])) == 2 and "tool_fs" not in by_env
    assert tool.adaptive_stats["deadline_cut"] == 2 * K and len(tool._ngu_pending) == 2
    assert tool.adaptive_stats["groups_emitted"] == 0 and math.adaptive_stats["groups_emitted"] == 2
    cut_ep = tool._ngu_pending[0].round_cut[0][0]
    assert cut_ep.resume_state["runner"].partial.finish_reason == "deadline"
    assert len(_local_workspaces(tmp_path)) == 2 * K  # kept for the resume

    iface.reset_cut()
    iface.hold, iface.epoch = False, 1
    g2 = _collect(wmt, iface, NO_CUT)
    by_env = _by_env(g2)
    assert tool.adaptive_stats["deadline_resumed"] == 2 * K
    assert tool.adaptive_stats["groups_emitted"] == 2
    _check_resumed_rollouts(by_env["tool_fs"])
    assert _local_workspaces(tmp_path) == []  # cleaned after scoring


def test_resume_after_rl_checkpoint_restore(rl_root, tmp_path):
    """The carried cut episodes survive rl_state's pickle (RL checkpoint) into a fresh agent."""
    env = _env(rl_root, tmp_path)
    wmt = WeightedMultiTask.from_config(json.loads(json.dumps(env)), parallel_generation_tasks=8)
    iface = DeadlineFake(policy=policy, hold=True)
    _collect(wmt, iface, CUT)
    blob = rl_state.dumps(wmt)
    fresh = WeightedMultiTask.from_config(json.loads(json.dumps(env)), parallel_generation_tasks=8)
    rl_state.restore(fresh, blob)
    assert rl_state.digest(rl_state.rl_state(fresh)) == rl_state.digest(blob)
    iface.reset_cut()
    iface.hold, iface.epoch = False, 1
    by_env = _by_env(_collect(fresh, iface, NO_CUT))
    _check_resumed_rollouts(by_env["tool_fs"])


def test_exempt_env_is_never_cut(rl_root, tmp_path):
    wmt = WeightedMultiTask.from_config(_env(rl_root, tmp_path, deadline="exempt"),
                                        parallel_generation_tasks=8)
    iface = DeadlineFake(policy=policy, hold=True)
    by_env = _by_env(_collect(wmt, iface, CUT))
    tool = wmt.agents[1]
    assert tool.adaptive_stats["deadline_cut"] == 0 and not tool._ngu_pending
    assert len(by_env["tool_fs"]) == 2
    assert all(r.reward == pytest.approx(1.0) for g in by_env["tool_fs"] for r in g.rollouts)
    assert any(getattr(r, "ignore_deadline", False) for r in iface.requests)


def test_mask_env_drops_and_frees(rl_root, tmp_path):
    wmt = WeightedMultiTask.from_config(_env(rl_root, tmp_path, deadline="mask"),
                                        parallel_generation_tasks=8)
    iface = DeadlineFake(policy=policy, hold=True)
    by_env = _by_env(_collect(wmt, iface, CUT))
    tool = wmt.agents[1]
    assert "tool_fs" not in by_env and not tool._ngu_pending
    assert tool.adaptive_stats["deadline_cut"] == 2 * K
    assert _local_workspaces(tmp_path) == []


def test_invalid_deadline_mode(rl_root, tmp_path):
    with pytest.raises(ValueError, match="deadline must be one of"):
        WeightedMultiTask.from_config(_env(rl_root, tmp_path, deadline="later"))


def test_unresumable_tools_are_exempt(rl_root, tmp_path):
    wmt = WeightedMultiTask.from_config(_env(rl_root, tmp_path), parallel_generation_tasks=8)
    tool = wmt.agents[1]
    assert tool.episode_deadline_mode({"tools": ["fs"]}) == "resume"
    assert tool.episode_deadline_mode({"tools": ["browser"]}) == "exempt"
    assert tool.episode_deadline_mode({"tools": ["fs"], "mcp": [{"name": "x"}]}) == "exempt"


# ----------------------------------------------------------------------------- runner level


class _TurnCutFake(DeadlineFake):
    """The deadline passes right after turn 0 (between turns)."""

    async def base_generate(self, request):
        out = await super().base_generate(request)
        self.cut = True
        return out


def test_runner_cut_between_turns_resumes_identically(tmp_path):
    from oellm_autoexp.rl.sandbox import Workspace

    msgs = [LLMChatMessage(role="user", content=FS_PROMPT)]

    def run(iface, resume=None, ctx=None):
        ws = Workspace.create(tmp_path / "rws") if ctx is None else ctx.workspace
        ctx = ctx or ToolContext(workspace=ws)
        trace = asyncio.run(EpisodeRunner({"max_turns": 4}).run(
            iface, msgs, build_toolset(["write_file"]), ctx, {"max_tokens": 4096}, resume=resume))
        return trace, ctx

    ref, _ = run(DeadlineFake(policy=policy))
    assert ref.stop_reason == "answer" and len(ref.responses) == 2

    iface = _TurnCutFake(policy=policy)
    cut, ctx = run(iface)
    assert cut.stop_reason == "deadline" and cut.resume_state.turn_idx == 1
    assert cut.resume_state.partial is None and len(cut.responses) == 1
    assert (Path(ctx.workspace.root) / "out.txt").read_text() == "hello"  # the tool ran before the cut
    # next collection: a fresh interface state without the deadline
    done, _ = run(DeadlineFake(policy=policy), resume=cut.resume_state, ctx=ctx)
    assert done.stop_reason == "answer"
    assert rollout_fields(done.responses) == rollout_fields(ref.responses)


def test_exempt_request_flag_and_runner(tmp_path):
    iface = _TurnCutFake(policy=policy)
    from oellm_autoexp.rl.sandbox import Workspace

    ctx = ToolContext(workspace=Workspace.create(tmp_path / "ews"))
    trace = asyncio.run(EpisodeRunner({"max_turns": 4}).run(
        iface, [LLMChatMessage(role="user", content=FS_PROMPT)], build_toolset(["write_file"]), ctx,
        {"max_tokens": 4096}, ignore_deadline=True))
    assert trace.stop_reason == "answer" and trace.resume_state is None
    assert all(r.ignore_deadline for r in iface.requests)


# ----------------------------------------------------------------------------- remote sandbox


@pytest.fixture
def service(tmp_path):
    cfg = {} if _has_sandbox() else {"require": []}
    svc = SandboxService(tmp_path / "svc_root", cfg, max_concurrency=4, token="tok")
    server, url = serve_in_thread(svc)
    yield svc, url
    server.shutdown()
    server.server_close()
    svc.close()


def test_remote_workspaces_pinned_and_resumed(rl_root, tmp_path, service, monkeypatch):
    svc, url = service
    monkeypatch.setenv("OELLM_RL_SANDBOX_ENDPOINTS", f"{url} tok")
    wmt = WeightedMultiTask.from_config(_env(rl_root, tmp_path), parallel_generation_tasks=8)
    iface = DeadlineFake(policy=policy, hold=True)
    _collect(wmt, iface, CUT)
    assert svc.stats()["workspaces"] == 2 * K and svc.stats()["workspaces_pinned"] == 2 * K
    svc.idle_ttl_s = 0.0
    assert svc.gc() == 0  # pinned past the idle TTL
    assert _local_workspaces(tmp_path) == []  # never a trainer-side workspace
    svc.idle_ttl_s = 3600.0
    iface.reset_cut()
    iface.hold, iface.epoch = False, 1
    by_env = _by_env(_collect(wmt, iface, NO_CUT))
    _check_resumed_rollouts(by_env["tool_fs"])
    assert svc.stats()["workspaces"] == 0


def test_remote_workspace_lost_is_infra_error(rl_root, tmp_path, service, monkeypatch):
    svc, url = service
    monkeypatch.setenv("OELLM_RL_SANDBOX_ENDPOINTS", f"{url} tok")
    wmt = WeightedMultiTask.from_config(_env(rl_root, tmp_path), parallel_generation_tasks=8)
    iface = DeadlineFake(policy=policy, hold=True)
    _collect(wmt, iface, CUT)
    for wid in list(svc._entries):  # the server lost them (restart / expiry)
        svc._drop(wid)
    iface.reset_cut()
    iface.hold = False
    groups = _collect(wmt, iface, NO_CUT)
    tool = wmt.agents[1]
    assert tool.adaptive_stats["infra_errors"] == 2 * K
    assert "tool_fs" not in _by_env([g for g in groups if not any(
        getattr(r, "infra_error", None) for r in g.rollouts)])


def test_release_frees_pinned_workspace(rl_root, tmp_path, service, monkeypatch):
    svc, url = service
    monkeypatch.setenv("OELLM_RL_SANDBOX_ENDPOINTS", f"{url} tok")
    wmt = WeightedMultiTask.from_config(_env(rl_root, tmp_path), parallel_generation_tasks=8)
    iface = DeadlineFake(policy=policy, hold=True)
    _collect(wmt, iface, CUT)
    tool = wmt.agents[1]
    eps = [ep for st in tool._ngu_pending for ep, _ in st.round_cut]
    for ep in eps:
        asyncio.run(tool.release_cut_episode(ep))
    assert svc.stats()["workspaces"] == 0
