"""Megatron-RL agents for our ChatML / Qwen-tool format (registered in
``megatron/rl/agent/registry.py``; configs in ``config/posttrain/rl_envs/``).

* :class:`OellmVerifiableAgent` -- single turn; reward from the task's ``verifier``
  (math, code, ifeval, qa, answer).
* :class:`OellmMathAgent` -- single-turn math (``problem``/``answer`` rows, boxed answers).
* :class:`OellmToolUseAgent` -- multi-turn tool use: per-episode workspace + sandbox,
  file-system / exec / offline-web / mocked-API tools, end-state verifiers.

Remote sandbox: with ``sandbox_endpoints`` (agent arg) or ``$OELLM_RL_SANDBOX_ENDPOINTS``
(set by scripts/posttrain/rl/rl_node.sh: ``@$RL_RUN_DIR/sandbox_endpoints.<job>_<step>``)
the workspaces, the fs / exec tools and the workspace verifiers run in the sandbox service
on the vLLM nodes (``rl/sandbox_service.py``), never next to the trainer. If no server takes
an episode the run fails loudly unless ``sandbox_fallback_local: true``.

Collection deadline (``deadline`` agent arg of OellmToolUseAgent, per environment in the env yaml):
``resume`` (default) -- an episode cut by the deadline keeps its state (conversation, turns with
token ids / logprobs / policy epochs, tool context, the workspace: pinned on the sandbox server for
``deadline_keep_s``) and continues in a later collection (``resume_episode``); episodes with
stateful external sessions (``mcp``, ``browser``) cannot be resumed and are exempt instead;
``exempt`` -- requests ignore the deadline (the collection waits for these episodes);
``mask`` -- cut episodes are dropped (the old behaviour). ``deadline_max_staleness`` overrides the
trainer's ``--rl-deadline-max-staleness`` for this environment.

All tasks come from local jsonl files (``rl/tasks.py``); nothing is downloaded at runtime.
Importing this module requires Megatron (``megatron.rl``) on the path.
"""

from __future__ import annotations

import contextvars
import copy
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

DEADLINE_MODES = ("resume", "exempt", "mask")
# tools whose state lives in an external session that does not survive a collection boundary
UNRESUMABLE_TOOLS = ("mcp", "browser")
DEFAULT_SYSTEM = "You are a helpful assistant."
MATH_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
DEFAULT_TOOL_SYSTEM = (
    "You are a helpful assistant that solves tasks by calling tools. Your working directory "
    "is /workspace. Call tools when you need information or need to act; when the task is "
    "done, reply with your final answer without a tool call. If the task asks for a short "
    "answer, put it in <answer></answer> tags."
)


class OellmEpisodeResult(EpisodeResult):
    """EpisodeResult carrying the reward computed while the workspace still existed (and, for an
    episode cut by the collection deadline, ``deadline_cut`` + ``resume_state``)."""


class EpisodeStateLost(RuntimeError):
    """A deadline-cut episode cannot be continued: its workspace is gone (dropped, not scored)."""

    is_infra_error = True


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


# the reward OellmVerifiableAgent._rollout_from_episode already computed (per asyncio task)
_PENDING_REWARD: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "oellm_pending_reward", default=None)


def task_length_budget(task: dict) -> int | None:
    """Per-task generation budget in tokens (``length_budget`` / ``token_budget``), used by
    Megatron-RL's L1-style length penalty (``--rl-length-target-coef``)."""
    value = task.get("length_budget", task.get("token_budget"))
    return int(value) if value is not None else None


def annotate_rollout(rollout, task: dict, info: dict | None):
    """Attach what Megatron-RL reads besides the reward: ``infra_error`` (drop from the group),
    ``length_budget`` (L1 length penalty) and the verifier ``info`` (error messages)."""
    info = dict(info or {})
    rollout.infra_error = info.get("infra_error")
    rollout.length_budget = task_length_budget(task)
    rollout.verifier_info = info
    return rollout


def _needs_sandbox(spec: dict) -> bool:
    if spec["type"] == "composite":
        return any(_needs_sandbox(p) for p in spec["parts"])
    return spec["type"] in ("command", "code")


def _needs_workspace(spec: dict) -> bool:
    if spec["type"] == "composite":
        return any(_needs_workspace(p) for p in spec["parts"])
    return spec["type"] in ("command", "code", "fs_state")


def resolve_sandbox_endpoints(arg=None):
    """The agent arg, else ``$OELLM_RL_SANDBOX_ENDPOINTS``; None = run locally. A string
    still holding an unset ``$VAR`` after expansion counts as unset."""
    spec = arg if arg else os.environ.get("OELLM_RL_SANDBOX_ENDPOINTS")
    if not spec:
        return None
    if isinstance(spec, str):
        spec = os.path.expandvars(spec).strip()
        if not spec or "$" in spec:
            return None
    return spec


class _RemoteSandboxMixin:
    """Lazily resolved sandbox-service pool (the endpoints file appears after the agents are
    built on some launch paths)."""

    _ISOLATION_KEYS = ("backend", "require", "seccomp", "ro_paths", "extra_ro_paths", "env",
                       "allow_connect_ports", "allow_unix_sockets", "image", "python")

    def _init_remote(self, endpoints, fallback_local: bool) -> None:
        self._remote_spec = resolve_sandbox_endpoints(endpoints)
        self._remote_fallback = bool(fallback_local)
        self._remote_warned = False

    def _pool(self):
        if not self._remote_spec:
            return None
        from .sandbox_service import SandboxServiceUnavailable, shared_pool

        try:
            pool = shared_pool(self._remote_spec)
        except SandboxServiceUnavailable:
            if not self._remote_fallback:
                raise
            logger.warning("sandbox service unavailable (%s); running tools locally",
                           self._remote_spec)
            return None
        local_only = sorted(k for k in self.sandbox_config if k in self._ISOLATION_KEYS)
        if local_only and not self._remote_warned:
            self._remote_warned = True
            logger.warning("%s: sandbox keys %s are ignored in remote mode; the sandbox "
                           "service's --sandbox-config sets them", self.env_id, local_only)
        return pool


class OellmVerifiableAgent(_RemoteSandboxMixin, RewardOnlyAgent):
    """Single-turn agent; reward from ``task["verifier"]``."""

    def __init__(self, tasks_path: str | list[str], validation_tasks_path: str | list[str] | None = None,
                 env_id: str = "oellm_verifiable", system_prompt: str | None = DEFAULT_SYSTEM,
                 prompt_suffix: str | None = None, default_verifier: str | None = None,
                 sandbox: dict | None = None, seed: int = 0, format_reward: float = 0.0,
                 sandbox_endpoints: str | list[str] | None = None,
                 sandbox_fallback_local: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.env_id = env_id
        self.system_prompt = system_prompt
        self.prompt_suffix = prompt_suffix
        self.default_verifier = default_verifier
        self.sandbox_config = dict(sandbox or {})
        self._init_remote(sandbox_endpoints, sandbox_fallback_local)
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

    async def score(self, response: str, golden: Any, finish_reason: str) -> tuple[float, dict]:
        """(reward, verifier info). A sandbox that cannot run the check is an infrastructure
        error (``info["infra_error"]``): Megatron-RL drops such rollouts from the GRPO group."""
        from .sandbox import SandboxUnavailable
        from .sandbox_service import SandboxServiceUnavailable

        spec = dict(_verifier(golden, self.default_verifier))
        if spec["type"] == "math" and self.format_reward:
            spec.setdefault("format_reward", self.format_reward)
        _thinking, visible, closed = split_thinking(response)
        try:
            pool = self._pool() if _needs_sandbox(spec) else None
            if pool is not None:  # model code runs on a vLLM node, not next to the trainer
                return await pool.verify(spec, sandbox=self.sandbox_config, visible=visible,
                                         finish_reason=finish_reason, think_closed=closed)
            sandbox = shared_sandbox(self.sandbox_config) if spec["type"] == "code" else None
            return await compute_reward(spec, visible=visible, finish_reason=finish_reason,
                                        think_closed=closed, sandbox=sandbox)
        except (SandboxServiceUnavailable, SandboxUnavailable) as exc:
            logger.warning("infrastructure error verifying task %s: %s", golden.get("id"), exc)
            return 0.0, {"infra_error": f"{type(exc).__name__}: {exc}"}

    async def get_reward(self, response: str, golden: Any, finish_reason: str) -> float:
        return (await self.score(response, golden, finish_reason))[0]

    async def _rollout_from_episode(self, request, episode, golden):
        """RewardOnlyAgent's rollout plus the verifier info (feedback for insight generation),
        an infrastructure error flag and the task's token budget (``length_budget``)."""
        last = episode.responses[-1]
        reward, info = await self.score(last.response.content, golden, last.finish_reason)
        token = _PENDING_REWARD.set(reward)
        try:
            rollout = await super()._rollout_from_episode(request, episode, golden)
        finally:
            _PENDING_REWARD.reset(token)
        return annotate_rollout(rollout, golden, info)

    async def get_trajectory_reward(self, responses, conversation, golden) -> float:
        pending = _PENDING_REWARD.get()
        if pending is not None:  # scored once in _rollout_from_episode
            return pending
        return await super().get_trajectory_reward(responses, conversation, golden)


class OellmMathAgent(OellmVerifiableAgent):
    """Math with boxed answers; rows ``{"problem"|"prompt"|"messages", "answer"}``."""

    def __init__(self, env_id: str = "oellm_math", prompt_suffix: str | None = MATH_SUFFIX,
                 **kwargs):
        super().__init__(env_id=env_id, prompt_suffix=prompt_suffix, default_verifier="math",
                         **kwargs)


class OellmToolUseAgent(_RemoteSandboxMixin, RewardOnlyAgent):
    """Multi-turn tool-use agent (see module docstring)."""

    def __init__(self, tasks_path: str | list[str], validation_tasks_path: str | list[str] | None = None,
                 env_id: str = "oellm_tool_use", system_prompt: str | None = DEFAULT_TOOL_SYSTEM,
                 tools: list[str] | None = None, episode: dict | None = None,
                 sandbox: dict | None = None, web_url: str | None = None,
                 web_store: str | None = None, web_autostart: dict | None = None,
                 netem: dict | None = None, invalid_call_penalty: float = 0.0, max_penalty: float = 0.5,
                 tokenizer_path: str | None = None, seed: int = 0,
                 sandbox_endpoints: str | list[str] | None = None,
                 sandbox_fallback_local: bool = False, deadline: str = "resume",
                 deadline_max_staleness: int | None = None, deadline_keep_s: float = 3600.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.env_id = env_id
        if deadline not in DEADLINE_MODES:
            raise ValueError(f"{env_id}: deadline must be one of {DEADLINE_MODES}, not {deadline!r}")
        self.deadline_mode = deadline
        # read by megatron/rl/agent/adaptive_sampling.py (None = the trainer's setting)
        self.deadline_max_staleness = deadline_max_staleness
        self.deadline_keep_s = float(deadline_keep_s)
        self.system_prompt = system_prompt
        self.default_tools = list(tools or ["fs", "exec"])
        self.episode_config = EpisodeConfig.from_dict(episode)
        self.max_turns = self.episode_config.max_turns
        self.sandbox_config = dict(sandbox or {})
        self._init_remote(sandbox_endpoints, sandbox_fallback_local)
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
            from .web.netem import autostart_kwargs
            from .web.service import ensure_service

            web_url = ensure_service(os.path.expandvars(web_autostart["store"]),
                                     int(web_autostart.get("port", 8765)),
                                     **autostart_kwargs(web_autostart, netem))
        if netem is not None:  # sandboxed processes reach the web via the replay proxy
            from .web.netem import apply_to_sandbox_config

            self.sandbox_config = apply_to_sandbox_config(
                self.sandbox_config, netem, web_url, (web_autostart or {}).get("store"))
        if web_url or web_store:
            from .tools.web import make_web_backend

            self._web = make_web_backend(web_url, os.path.expandvars(web_store) if web_store else None)

    def get_dataset(self, validation: bool = False) -> TaskSet:
        return self._val if validation and self._val is not None else self._train

    @property
    def supports_deadline_resume(self) -> bool:
        """Cut episodes are continued in a later collection (adaptive_sampling.deadline_resumable)."""
        return self.deadline_mode == "resume"

    def episode_deadline_mode(self, task: dict) -> str:
        """``resume`` / ``exempt`` / ``mask`` for one task: tasks with stateful external sessions
        (MCP servers, a browser) cannot be resumed and are exempt instead."""
        if self.deadline_mode != "resume":
            return self.deadline_mode
        names = expand_tool_names(task.get("tools", self.default_tools))
        if task.get("mcp") or task.get("browser") or any(n in UNRESUMABLE_TOOLS for n in names):
            return "exempt"
        return "resume"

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
        return build_toolset(names, task.get("mock_api"), task.get("mcp"), web=getattr(self, "web", None),
                             browser_spec=task.get("browser"))

    def task_messages(self, task: dict) -> list[LLMChatMessage]:
        return build_messages(task, self.system_prompt, self._toolset(task).schemas())

    async def _remote_workspace(self, task: dict, toolset):
        """A workspace on a sandbox server, or None for local execution."""
        from .sandbox_service import REMOTE_TOOLS, SandboxServiceUnavailable

        remote_tools = [n for n in toolset.names() if n in REMOTE_TOOLS]
        if not remote_tools and not _needs_workspace(task["verifier"]):
            return None  # web / mock-API only: nothing to isolate
        pool = self._pool()
        if pool is None:
            return None
        spec = task.get("workspace") or {}
        if spec.get("image"):
            raise ValueError(f"task {task.get('id')}: apptainer images are not supported by the "
                             "remote sandbox service")
        try:
            return await pool.create(files=spec.get("files"), archive=spec.get("archive"),
                                     sandbox=self.sandbox_config, tools=remote_tools,
                                     key=str(task.get("problem_id", task.get("id", ""))))
        except SandboxServiceUnavailable:
            if not self._remote_fallback:
                raise
            logger.warning("no sandbox server for task %s; running it locally", task.get("id"))
            return None

    def _resume_state(self, trace, ctx: ToolContext, remote, ws) -> dict:
        """Everything a later collection needs to continue a deadline-cut episode (picklable)."""
        return {
            "runner": trace.resume_state,
            "call_log": copy.deepcopy(ctx.call_log),
            "mock_state": copy.deepcopy(ctx.mock_api.state) if ctx.mock_api is not None else None,
            "fatal": ctx.fatal,
            "infra_error": ctx.extra.get("infra_error"),
            "remote": remote.descriptor() if remote is not None else None,
            "workspace_root": str(ws.root) if ws is not None else None,
        }

    async def _restore_context(self, task: dict, saved: dict):
        """(tool context, remote workspace or None) of a resumed episode."""
        ctx = ToolContext(web=self._web, mock_api=MockState(task.get("mock_api")))
        if saved.get("mock_state") is not None:
            ctx.mock_api.state = copy.deepcopy(saved["mock_state"])
        ctx.call_log = copy.deepcopy(saved.get("call_log") or [])
        ctx.fatal = saved.get("fatal")
        if saved.get("infra_error"):
            ctx.extra["infra_error"] = saved["infra_error"]
        if not saved.get("remote"):
            return ctx, None
        pool = self._pool()
        if pool is None:
            raise EpisodeStateLost(f"task {task.get('id')}: no sandbox service to resume the "
                                   "episode's remote workspace")
        remote = pool.attach(saved["remote"])
        await remote.keep(0)  # unpin (the idle TTL applies again); RemoteLost if it is gone
        return ctx, remote

    @staticmethod
    def _reopen_workspace(saved: dict) -> Workspace:
        root = saved.get("workspace_root")
        if not root or not os.path.isdir(root):
            raise EpisodeStateLost(f"workspace {root} of a deadline-cut episode is gone")
        return Workspace(root)

    async def release_cut_episode(self, episode) -> None:
        """Free the workspace a deadline-cut episode kept (called by adaptive_sampling when the
        episode will not be continued)."""
        saved = getattr(episode, "resume_state", None)
        if not saved:
            return
        episode.resume_state = None
        if saved.get("remote"):
            from .sandbox_service import RemoteLost

            pool = self._pool()
            if pool is not None:
                try:
                    await pool.attach(saved["remote"]).close()
                except RemoteLost:
                    pass
        elif saved.get("workspace_root") and os.path.isdir(saved["workspace_root"]):
            Workspace(saved["workspace_root"]).cleanup()

    async def run_task_episode(self, task: dict, interface, generation_args,
                               resume_episode=None) -> OellmEpisodeResult:
        """Run one tool episode, or continue ``resume_episode`` (cut by the collection deadline)."""
        from .sandbox_service import RemoteToolSet

        toolset = self._toolset(task)
        mode = self.episode_deadline_mode(task)
        saved = getattr(resume_episode, "resume_state", None) if resume_episode is not None else None
        if resume_episode is not None and saved is None:
            raise EpisodeStateLost(f"task {task.get('id')}: the cut episode has no resume state")
        if saved is None:
            messages = build_messages(task, self.system_prompt, toolset.schemas())
            ctx = ToolContext(web=self._web, mock_api=MockState(task.get("mock_api")))
            remote = await self._remote_workspace(task, toolset)
        else:
            messages = None
            ctx, remote = await self._restore_context(task, saved)
        ws = sandbox = None
        if remote is not None:
            toolset = RemoteToolSet(toolset)
            ctx.extra["remote"] = remote
        else:
            needs_exec = any(n in toolset for n in ("bash", "python")) or \
                _needs_sandbox(task["verifier"])
            sandbox = self._sandbox_for(task) if needs_exec else None
            ws = self._make_workspace(task) if saved is None else self._reopen_workspace(saved)
            ctx.workspace, ctx.sandbox = ws, sandbox
        runner = self._runner
        if task.get("max_turns"):
            runner = EpisodeRunner(
                EpisodeConfig(**{**self.episode_config.__dict__, "max_turns": task["max_turns"]}),
                count_tokens=self._runner.count_tokens)
        kept = False  # workspace kept for a later collection
        try:
            trace = await runner.run(interface, messages, toolset, ctx, generation_args,
                                     resume=saved["runner"] if saved else None,
                                     ignore_deadline=mode == "exempt")
            if trace.stop_reason == "deadline":
                result = OellmEpisodeResult(trace.responses, trace.conversation)
                result.deadline_cut = True
                result.reward = 0.0
                result.info = {"stop_reason": "deadline", "turns": len(trace.turns)}
                result.trace = trace
                if mode == "resume":
                    if remote is not None:  # pinned beyond the idle TTL until resumed / released
                        await remote.keep(self.deadline_keep_s)
                    result.resume_state = self._resume_state(trace, ctx, remote, ws)
                    kept = True
                return result
            last = trace.responses[-1] if trace.responses else None
            finish = last.finish_reason if last is not None else "length"
            if trace.stop_reason in ("max_turns", "context") and trace.turns and trace.turns[-1].calls:
                finish = "length"  # never concluded: no final answer
            try:
                if remote is not None:
                    reward, info = await remote.verify(
                        task["verifier"], visible=trace.final_text, finish_reason=finish,
                        think_closed=trace.think_closed, call_log=ctx.call_log,
                        mock_state=ctx.mock_api.state)
                else:
                    reward, info = await compute_reward(
                        task["verifier"], visible=trace.final_text, finish_reason=finish,
                        think_closed=trace.think_closed, workspace=ws, sandbox=sandbox,
                        call_log=ctx.call_log, mock_state=ctx.mock_api.state)
            except Exception as exc:  # a broken verifier must not kill the run
                if getattr(exc, "is_infra_error", False):  # sandbox server lost: drop, never a 0 reward
                    logger.warning("infrastructure error verifying task %s: %s", task.get("id"), exc)
                    raise
                logger.exception("verifier failed for task %s", task.get("id"))
                reward, info = 0.0, {"verifier_error": repr(exc)}
            if ctx.extra.get("infra_error"):  # sandbox server lost mid-episode
                info = {**info, "infra_error": ctx.extra["infra_error"]}
            penalty = min(self.max_penalty, self.invalid_call_penalty * trace.n_invalid_calls)
            reward -= penalty
        finally:
            if not kept:
                if ws is not None:
                    ws.cleanup()
                if remote is not None:
                    await remote.close()
        result = OellmEpisodeResult(trace.responses, trace.conversation)
        result.reward = reward
        result.info = {"stop_reason": trace.stop_reason, "turns": len(trace.responses),
                       "tool_calls": trace.n_tool_calls, "invalid_calls": trace.n_invalid_calls,
                       "tool_errors": trace.n_tool_errors, "penalty": penalty,
                       "resumed": saved is not None, **info}
        result.trace = trace
        return result

    async def _build_rollout(self, request, task: dict, episode: OellmEpisodeResult):
        responses = episode.responses
        common = dict(reward=episode.reward, env_id=self.env_id, problem_id=task["problem_id"])
        info = getattr(episode, "info", None)
        if isinstance(request.inference_interface, ReturnsTokens):
            fields = rollout_fields(responses, self.episode_config.rollout_mode,
                                    self.episode_config.eod_token_id)
            return annotate_rollout(TokenRollout(**fields, **common), task, info)
        return annotate_rollout(
            Rollout(trajectory=[r.raw_text for r in responses],
                    policy_epoch=[r.policy_epoch for r in responses],
                    kv_cache_epoch=[r.kv_cache_epoch for r in responses],
                    num_evictions=[r.num_evictions for r in responses], **common), task, info)

    async def prepare_group_rollout(self, request: GroupedRolloutRequest | RolloutRequest
                                    ) -> GroupRolloutParams:
        return self.params_for_task(request, self.get_dataset(request.validation).sample())

    def params_for_task(self, request, task: dict) -> GroupRolloutParams:
        """Episode / rollout builders for one task row (also rebuilds NGU carry-over prompts
        from an RL checkpoint, megatron/rl/rl_state.py)."""
        return GroupRolloutParams(
            run_episode=functools.partial(self.run_task_episode, task,
                                          request.inference_interface, request.generation_args),
            build_rollout=functools.partial(self._build_rollout, request, task),
            task=task,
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
