"""Megatron-RL agents for our ChatML / Qwen-tool format (registered in
``megatron/rl/agent/registry.py``; configs in ``config/posttrain/rl_envs/``).

* :class:`OellmVerifiableAgent` -- single turn; reward from the task's ``verifier``
  (math, code, ifeval, qa, answer).
* :class:`OellmMathAgent` -- single-turn math (``problem``/``answer`` rows, boxed answers).
* :class:`OellmToolUseAgent` -- multi-turn tool use: per-episode workspace + sandbox,
  file-system / exec / offline-web / mocked-API tools, end-state verifiers.

All tasks come from local jsonl files (``rl/tasks.py``); nothing is downloaded at runtime.
Importing this module requires Megatron (``megatron.rl``) on the path.
"""

from __future__ import annotations

import functools
import logging
import os
import tarfile
from typing import Any

from megatron.rl.agent.api import (
    EpisodeResult,
    EvaluationRequest,
    GroupedRolloutRequest,
    GroupRolloutParams,
    RewardEvaluationResult,
    Rollout,
    RolloutRequest,
    TokenRollout,
)
from megatron.rl.agent.reward_only_agent import RewardOnlyAgent, RewardOnlyEvaluationResponse
from megatron.rl.inference import LLMChatMessage, ReturnsTokens

from .chat import split_thinking, system_with_tools
from .episode import EpisodeConfig, EpisodeRunner, rollout_fields
from .rewards import compute_reward
from .sandbox import Workspace, shared_sandbox
from .tasks import TaskSet
from .tools import ToolContext, build_toolset, expand_tool_names
from .tools.mock_api import MockState

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM = "You are a helpful assistant."
MATH_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
DEFAULT_TOOL_SYSTEM = (
    "You are a helpful assistant that solves tasks by calling tools. Your working directory "
    "is /workspace. Call tools when you need information or need to act; when the task is "
    "done, reply with your final answer without a tool call. If the task asks for a short "
    "answer, put it in <answer></answer> tags."
)


class OellmEpisodeResult(EpisodeResult):
    """EpisodeResult carrying the reward computed while the workspace still existed."""


def build_messages(task: dict, default_system: str | None, tool_schemas=None,
                   prompt_suffix: str | None = None) -> list[LLMChatMessage]:
    if task.get("messages"):
        msgs = [dict(m) for m in task["messages"]]
    else:
        text = task.get("prompt") or task.get("problem") or task.get("question")
        if text is None:
            raise ValueError(f"task {task.get('id')} has no messages/prompt/problem")
        msgs = [{"role": "user", "content": text}]
    if prompt_suffix and msgs[-1]["role"] == "user":
        msgs[-1]["content"] = f"{msgs[-1]['content']}\n\n{prompt_suffix}"
    system = task.get("system", default_system)
    if msgs[0]["role"] == "system":
        system = msgs.pop(0)["content"]
    system = system_with_tools(system, tool_schemas or [])
    out = [LLMChatMessage(role="system", content=system)] if system else []
    return out + [LLMChatMessage(role=m["role"], content=m["content"]) for m in msgs]


def _verifier(task: dict, default: str | None) -> dict:
    if "verifier" in task:
        return task["verifier"]
    if default == "math" or "answer" in task:
        return {"type": "math", "answer": task["answer"]}
    raise ValueError(f"task {task.get('id')} has no verifier")


def _needs_sandbox(spec: dict) -> bool:
    if spec["type"] == "composite":
        return any(_needs_sandbox(p) for p in spec["parts"])
    return spec["type"] in ("command", "code")


class OellmVerifiableAgent(RewardOnlyAgent):
    """Single-turn agent; reward from ``task["verifier"]``."""

    def __init__(self, tasks_path: str | list[str], validation_tasks_path: str | list[str] | None = None,
                 env_id: str = "oellm_verifiable", system_prompt: str | None = DEFAULT_SYSTEM,
                 prompt_suffix: str | None = None, default_verifier: str | None = None,
                 sandbox: dict | None = None, seed: int = 0, format_reward: float = 0.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.env_id = env_id
        self.system_prompt = system_prompt
        self.prompt_suffix = prompt_suffix
        self.default_verifier = default_verifier
        self.sandbox_config = dict(sandbox or {})
        self.format_reward = format_reward
        self._train = TaskSet(tasks_path, seed=seed)
        self._val = TaskSet(validation_tasks_path, seed=seed, shuffle=False,
                            rank_offset=False) if validation_tasks_path else None

    def get_dataset(self, validation: bool = False) -> TaskSet:
        return self._val if validation and self._val is not None else self._train

    def _prompt(self, task: dict) -> list[LLMChatMessage]:
        return build_messages(task, self.system_prompt, prompt_suffix=self.prompt_suffix)

    async def get_prompt(self, validation: bool = False) -> tuple[list[LLMChatMessage], dict]:
        task = self.get_dataset(validation).sample()
        return self._prompt(task), task

    async def evaluation_prompts(self, num_prompts: int, validation: bool = False):
        return [(self._prompt(t), t) for t in self.get_dataset(validation).first(num_prompts)]

    async def get_reward(self, response: str, golden: Any, finish_reason: str) -> float:
        spec = dict(_verifier(golden, self.default_verifier))
        if spec["type"] == "math" and self.format_reward:
            spec.setdefault("format_reward", self.format_reward)
        _thinking, visible, closed = split_thinking(response)
        sandbox = shared_sandbox(self.sandbox_config) if spec["type"] == "code" else None
        reward, _info = await compute_reward(spec, visible=visible, finish_reason=finish_reason,
                                             think_closed=closed, sandbox=sandbox)
        return reward


class OellmMathAgent(OellmVerifiableAgent):
    """Math with boxed answers; rows ``{"problem"|"prompt"|"messages", "answer"}``."""

    def __init__(self, env_id: str = "oellm_math", prompt_suffix: str | None = MATH_SUFFIX,
                 **kwargs):
        super().__init__(env_id=env_id, prompt_suffix=prompt_suffix, default_verifier="math",
                         **kwargs)


class OellmToolUseAgent(RewardOnlyAgent):
    """Multi-turn tool-use agent (see module docstring)."""

    def __init__(self, tasks_path: str | list[str], validation_tasks_path: str | list[str] | None = None,
                 env_id: str = "oellm_tool_use", system_prompt: str | None = DEFAULT_TOOL_SYSTEM,
                 tools: list[str] | None = None, episode: dict | None = None,
                 sandbox: dict | None = None, web_url: str | None = None,
                 web_store: str | None = None, web_autostart: dict | None = None,
                 invalid_call_penalty: float = 0.0, max_penalty: float = 0.5,
                 tokenizer_path: str | None = None, seed: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.env_id = env_id
        self.system_prompt = system_prompt
        self.default_tools = list(tools or ["fs", "exec"])
        self.episode_config = EpisodeConfig.from_dict(episode)
        self.max_turns = self.episode_config.max_turns
        self.sandbox_config = dict(sandbox or {})
        self.invalid_call_penalty = invalid_call_penalty
        self.max_penalty = max_penalty
        self._train = TaskSet(tasks_path, seed=seed)
        self._val = TaskSet(validation_tasks_path, seed=seed, shuffle=False,
                            rank_offset=False) if validation_tasks_path else None
        count_tokens = None
        tokenizer_path = os.path.expandvars(tokenizer_path) if tokenizer_path else None
        if tokenizer_path and "$" in tokenizer_path:
            logger.warning("tokenizer_path %s not set; estimating token counts", tokenizer_path)
            tokenizer_path = None
        if tokenizer_path:  # exact budgets: vLLM rejects prompt + max_tokens > max_model_len
            from transformers import AutoTokenizer  # local path only; offline

            tok = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
            count_tokens = lambda s: len(tok.encode(s, add_special_tokens=False))  # noqa: E731
        self._runner = EpisodeRunner(self.episode_config, count_tokens=count_tokens)
        self._web = None
        if web_autostart:
            from .web.service import ensure_service

            web_url = ensure_service(os.path.expandvars(web_autostart["store"]),
                                     int(web_autostart.get("port", 8765)))
        if web_url or web_store:
            from .tools.web import make_web_backend

            self._web = make_web_backend(web_url, os.path.expandvars(web_store) if web_store else None)

    def get_dataset(self, validation: bool = False) -> TaskSet:
        return self._val if validation and self._val is not None else self._train

    # ---------------------------------------------------------------- episode
    def _sandbox_for(self, task: dict):
        image = (task.get("workspace") or {}).get("image")
        cfg = dict(self.sandbox_config)
        if image:
            cfg.update(backend="apptainer", image=os.path.expandvars(image))
        return shared_sandbox(cfg)

    def _make_workspace(self, task: dict) -> Workspace:
        spec = task.get("workspace") or {}
        ws = Workspace.create(self.sandbox_config.get("workspace_root"),
                              files=spec.get("files"))
        if spec.get("archive"):
            with tarfile.open(os.path.expandvars(spec["archive"])) as tar:
                tar.extractall(ws.root, filter="data")
        return ws

    def _toolset(self, task: dict):
        names = expand_tool_names(task.get("tools", self.default_tools))
        return build_toolset(names, task.get("mock_api"))

    def task_messages(self, task: dict) -> list[LLMChatMessage]:
        return build_messages(task, self.system_prompt, self._toolset(task).schemas())

    async def run_task_episode(self, task: dict, interface, generation_args) -> OellmEpisodeResult:
        toolset = self._toolset(task)
        messages = build_messages(task, self.system_prompt, toolset.schemas())
        needs_exec = any(n in toolset for n in ("bash", "python")) or \
            _needs_sandbox(task["verifier"])
        sandbox = self._sandbox_for(task) if needs_exec else None
        ws = self._make_workspace(task)
        ctx = ToolContext(workspace=ws, sandbox=sandbox, web=self._web,
                          mock_api=MockState(task.get("mock_api")))
        runner = self._runner
        if task.get("max_turns"):
            runner = EpisodeRunner(
                EpisodeConfig(**{**self.episode_config.__dict__, "max_turns": task["max_turns"]}),
                count_tokens=self._runner.count_tokens)
        try:
            trace = await runner.run(interface, messages, toolset, ctx, generation_args)
            last = trace.responses[-1] if trace.responses else None
            finish = last.finish_reason if last is not None else "length"
            if trace.stop_reason in ("max_turns", "context") and trace.turns and trace.turns[-1].calls:
                finish = "length"  # never concluded: no final answer
            try:
                reward, info = await compute_reward(
                    task["verifier"], visible=trace.final_text, finish_reason=finish,
                    think_closed=trace.think_closed, workspace=ws, sandbox=sandbox,
                    call_log=ctx.call_log, mock_state=ctx.mock_api.state)
            except Exception as exc:  # a broken verifier must not kill the run
                logger.exception("verifier failed for task %s", task.get("id"))
                reward, info = 0.0, {"verifier_error": repr(exc)}
            penalty = min(self.max_penalty, self.invalid_call_penalty * trace.n_invalid_calls)
            reward -= penalty
        finally:
            ws.cleanup()
        result = OellmEpisodeResult(trace.responses, trace.conversation)
        result.reward = reward
        result.info = {"stop_reason": trace.stop_reason, "turns": len(trace.responses),
                       "tool_calls": trace.n_tool_calls, "invalid_calls": trace.n_invalid_calls,
                       "tool_errors": trace.n_tool_errors, "penalty": penalty, **info}
        result.trace = trace
        return result

    async def _build_rollout(self, request, task: dict, episode: OellmEpisodeResult):
        responses = episode.responses
        common = dict(reward=episode.reward, env_id=self.env_id, problem_id=task["problem_id"])
        if isinstance(request.inference_interface, ReturnsTokens):
            fields = rollout_fields(responses, self.episode_config.rollout_mode,
                                    self.episode_config.eod_token_id)
            return TokenRollout(**fields, **common)
        return Rollout(trajectory=[r.raw_text for r in responses],
                       policy_epoch=[r.policy_epoch for r in responses],
                       kv_cache_epoch=[r.kv_cache_epoch for r in responses],
                       num_evictions=[r.num_evictions for r in responses], **common)

    async def prepare_group_rollout(self, request: GroupedRolloutRequest | RolloutRequest
                                    ) -> GroupRolloutParams:
        task = self.get_dataset(request.validation).sample()
        return GroupRolloutParams(
            run_episode=functools.partial(self.run_task_episode, task,
                                          request.inference_interface, request.generation_args),
            build_rollout=functools.partial(self._build_rollout, request, task),
        )

    # ---------------------------------------------------------------- evaluation
    async def get_prompt(self, validation: bool = False):
        task = self.get_dataset(validation).sample()
        return self.task_messages(task), task

    async def evaluation_prompts(self, num_prompts: int, validation: bool = False):
        return [(self.task_messages(t), t) for t in self.get_dataset(validation).first(num_prompts)]

    async def get_reward(self, response, golden, finish_reason):  # pragma: no cover
        raise NotImplementedError("tool-use rewards are computed per episode")

    async def _evaluation(self, prompt, golden: dict, request: EvaluationRequest):
        episode = await self.run_task_episode(golden, request.inference_interface,
                                              request.generation_args)
        result = RewardEvaluationResult(
            env_id=self.env_id, prompt=prompt, response=episode.responses[-1].response,
            reward=episode.reward, problem_id=golden["problem_id"])
        return RewardOnlyEvaluationResponse(results=[result], env_id=self.env_id)
