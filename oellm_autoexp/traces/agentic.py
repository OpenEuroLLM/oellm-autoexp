"""Agentic traces: a teacher driven through our RL environments (oellm_autoexp/rl), so the
trace carries real tool results produced by our tools, sandbox, offline web and mocked APIs,
and is recorded in our format.

The episode loop is ``rl.episode.EpisodeRunner`` unchanged. :class:`TeacherInterface` sits
between it and the teacher's OpenAI-compatible server:

* request: the runner's conversation is in OUR format (system turn with a ``<tools>`` block,
  assistant texts with ``<think>`` / ``<tool_call>`` JSON, ``tool`` turns wrapped in
  ``<tool_response>``). It is converted to OpenAI chat messages -- the ``<tools>`` block is
  removed and the schemas go into ``tools=``; assistant turns become ``content`` +
  ``reasoning_content`` (interleaved thinking, for teachers whose template keeps it) +
  ``tool_calls`` with ids; tool turns become ``role: tool`` with the matching
  ``tool_call_id`` -- so the teacher sees its OWN chat template and native tool-call format
  (the server's tool parser turns its output back into structured calls).
* response: the structured reply is rendered back into our assistant text
  (``<think>\\n...\\n</think>\\n\\n{content}\\n<tool_call>\\n{"name": .., "arguments": ..}\\n
  </tool_call>``), which the runner parses with our parser and executes with our tools.

The record keeps the whole conversation in our format plus the tool schemas; convert.py turns
it into SFT messages.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import tarfile
import time
from typing import Any, Mapping, Sequence

from oellm_autoexp.rl.chat import system_with_tools
from oellm_autoexp.rl.episode import EpisodeConfig, EpisodeRunner, parse_tool_calls
from oellm_autoexp.rl.rewards import compute_reward
from oellm_autoexp.rl.sandbox import Workspace, shared_sandbox
from oellm_autoexp.rl.tools import ToolContext, build_toolset, expand_tool_names
from oellm_autoexp.rl.tools.mock_api import MockState

from .client import OpenAIClient
from .convert import split_inline_reasoning

# same text as rl/agents.py DEFAULT_TOOL_SYSTEM (that module needs Megatron to import)
DEFAULT_TOOL_SYSTEM = (
    "You are a helpful assistant that solves tasks by calling tools. Your working directory "
    "is /workspace. Call tools when you need information or need to act; when the task is "
    "done, reply with your final answer without a tool call. If the task asks for a short "
    "answer, put it in <answer></answer> tags."
)
_TOOLS_BLOCK = re.compile(r"\n*<tools>\n.*?\n</tools>\s*$", re.S)


@dataclasses.dataclass
class _Request:
    prompt: list
    generation_args: Any


@dataclasses.dataclass
class Msg:
    """Message object (EpisodeRunner reads ``.content`` and builds tool turns with
    ``type(msg)(role=..., content=...)``)."""
    role: str
    content: str


def _as_dict(m) -> dict:
    return dict(m) if isinstance(m, Mapping) else {"role": m.role, "content": m.content}


@dataclasses.dataclass
class _Response:
    response: Msg
    finish_reason: str
    usage: dict
    latency_s: float
    token_ids: Any = None
    prompt_length: Any = None


def render_assistant(content: str, reasoning: str | None, tool_calls: Sequence[Mapping]) -> str:
    """Structured reply -> our assistant text (the HF template / Megatron rendering)."""
    if not reasoning:
        reasoning, content, _ = split_inline_reasoning(content or "")
    text = f"<think>\n{(reasoning or '').strip()}\n</think>\n\n{(content or '').strip()}"
    for c in tool_calls:
        args = c.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                pass
        args_json = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        text += ("\n" if text else "") + "<tool_call>\n" + json.dumps(
            {"name": c.get("name"), "arguments": "__ARGS__"}, ensure_ascii=False).replace(
            '"__ARGS__"', args_json) + "\n</tool_call>"
    return text


def to_openai_messages(conversation: Sequence[Mapping], send_reasoning: bool = True) -> list[dict]:
    """Our-format conversation -> OpenAI messages (tool_call ids generated per turn)."""
    out: list[dict] = []
    pending: list[str] = []  # ids of the last assistant turn's calls, in order
    turn = 0
    for m in conversation:
        role = m["role"] if isinstance(m, Mapping) else m.role
        content = m["content"] if isinstance(m, Mapping) else m.content
        if role == "system":
            out.append({"role": "system", "content": _TOOLS_BLOCK.sub("", content)})
        elif role == "assistant":
            calls, visible, _closed = parse_tool_calls(content, max_calls=64)
            reasoning, _v, _ = split_inline_reasoning(content)
            vis = re.sub(r"<tool_call>.*?</tool_call>", "", visible, flags=re.S).strip()
            msg: dict = {"role": "assistant", "content": vis}
            if send_reasoning and reasoning:
                msg["reasoning_content"] = reasoning
            ok = [c for c in calls if c.ok]
            pending = [f"call_{turn}_{i}" for i in range(len(ok))]
            if ok:
                msg["tool_calls"] = [{"id": pending[i], "type": "function",
                                      "function": {"name": c.name,
                                                   "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
                                     for i, c in enumerate(ok)]
            out.append(msg)
            turn += 1
        elif role == "tool":
            c = content.strip()
            if c.startswith("<tool_response>") and c.endswith("</tool_response>"):
                c = c[len("<tool_response>"):-len("</tool_response>")].strip("\n")
            tid = pending.pop(0) if pending else f"call_{turn}_x"
            out.append({"role": "tool", "tool_call_id": tid, "content": c})
        else:
            out.append({"role": role, "content": content})
    return out


class TeacherInterface:
    """The ``interface`` EpisodeRunner expects (prepare_request / agenerate)."""

    def __init__(self, client: OpenAIClient, tool_schemas: Sequence[Mapping], sampling: Mapping | None = None,
                 extra_body: Mapping | None = None, send_reasoning: bool = True):
        self.client = client
        self.tool_schemas = list(tool_schemas)
        self.sampling = dict(sampling or {})
        self.extra_body = dict(extra_body or {})
        self.send_reasoning = send_reasoning
        self.calls: list[dict] = []  # per-turn usage / timing

    def prepare_request(self, conversation, generation_args):
        if isinstance(conversation, str):
            conversation = [{"role": "user", "content": conversation}]
        return _Request(list(conversation), generation_args)

    async def agenerate(self, request: _Request) -> _Response:
        sampling = dict(self.sampling)
        ga = request.generation_args or {}
        if isinstance(ga, Mapping) and ga.get("max_tokens"):
            sampling["max_tokens"] = min(int(ga["max_tokens"]), int(sampling.get("max_tokens", 1 << 30)))
        msgs = to_openai_messages(request.prompt, self.send_reasoning)
        res = await self.client.chat(msgs, n=1, sampling=sampling, tools=self.tool_schemas or None,
                                     extra_body=self.extra_body)
        ch = res.choices[0]
        text = render_assistant(ch.content, ch.reasoning, ch.tool_calls)
        self.calls.append({"usage": res.usage, "latency_s": res.latency_s, "finish_reason": ch.finish_reason,
                           "n_tool_calls": len(ch.tool_calls)})
        return _Response(Msg("assistant", text), ch.finish_reason, res.usage, res.latency_s)


async def run_agentic(task: Mapping[str, Any], client: OpenAIClient, sampling: Mapping | None = None,
                      extra_body: Mapping | None = None, episode: Mapping | None = None,
                      sandbox_config: Mapping | None = None, web=None, system_prompt: str | None = None,
                      send_reasoning: bool = True, default_tools: Sequence[str] = ("fs", "exec")) -> dict:
    """One episode of an rl/tasks.py tool task with the teacher; returns the record fields
    (conversation in our format, tools, reward, episode stats, per-turn usage)."""
    names = expand_tool_names(task.get("tools", list(default_tools)))
    toolset = build_toolset(names, task.get("mock_api"), task.get("mcp"), web=web,
                            browser_spec=task.get("browser"))
    schemas = toolset.schemas()
    if task.get("messages"):
        msgs = [dict(m) for m in task["messages"]]
    else:
        msgs = [{"role": "user", "content": task.get("prompt") or task.get("problem") or task.get("question")}]
    system = task.get("system", system_prompt or DEFAULT_TOOL_SYSTEM)
    if msgs[0]["role"] == "system":
        system = msgs.pop(0)["content"]
    conv = [{"role": "system", "content": system_with_tools(system, schemas)}] + msgs
    cfg = EpisodeConfig.from_dict(dict(episode or {}))
    if task.get("max_turns"):
        cfg = dataclasses.replace(cfg, max_turns=int(task["max_turns"]))
    sb_cfg = dict(sandbox_config or {})
    ws_spec = task.get("workspace") or {}
    if ws_spec.get("image"):
        sb_cfg.update(backend="apptainer", image=os.path.expandvars(ws_spec["image"]))
    needs_exec = any(n in toolset for n in ("bash", "python")) or task["verifier"]["type"] in ("command", "code") \
        or (task["verifier"]["type"] == "composite"
            and any(p["type"] in ("command", "code") for p in task["verifier"]["parts"]))
    sandbox = shared_sandbox(sb_cfg) if needs_exec else None
    ws = Workspace.create(sb_cfg.get("workspace_root"), files=ws_spec.get("files"))
    if ws_spec.get("archive"):
        with tarfile.open(os.path.expandvars(ws_spec["archive"])) as tar:
            tar.extractall(ws.root, filter="data")
    ctx = ToolContext(workspace=ws, sandbox=sandbox, web=web, mock_api=MockState(task.get("mock_api")))
    iface = TeacherInterface(client, schemas, sampling, extra_body, send_reasoning)
    t0 = time.time()
    try:
        trace = await EpisodeRunner(cfg).run(iface, conv, toolset, ctx, {"max_tokens": cfg.max_tokens_per_turn})
        last = trace.responses[-1] if trace.responses else None
        finish = last.finish_reason if last is not None else "length"
        if trace.stop_reason in ("max_turns", "context") and trace.turns and trace.turns[-1].calls:
            finish = "length"
        try:
            reward, info = await compute_reward(task["verifier"], visible=trace.final_text, finish_reason=finish,
                                                think_closed=trace.think_closed, workspace=ws, sandbox=sandbox,
                                                call_log=ctx.call_log, mock_state=ctx.mock_api.state)
        except Exception as exc:
            reward, info = 0.0, {"verifier_error": repr(exc)[:500]}
    finally:
        ws.cleanup()
    thr = float(task["verifier"].get("correct_threshold", 1.0))
    usage = {"prompt_tokens": sum(c["usage"].get("prompt_tokens", 0) for c in iface.calls),
             "completion_tokens": sum(c["usage"].get("completion_tokens", 0) for c in iface.calls)}
    return {
        "conversation": [_as_dict(m) for m in trace.conversation],
        "tools": schemas,
        "finish_reason": finish,
        "stop_reason": trace.stop_reason,
        "usage": usage,
        "turns": iface.calls,
        "episode": {"turns": len(trace.responses), "tool_calls": trace.n_tool_calls,
                    "invalid_calls": trace.n_invalid_calls, "tool_errors": trace.n_tool_errors,
                    "wall_s": round(time.time() - t0, 3)},
        "verify": {"reward": float(reward), "correct": float(reward) >= thr - 1e-9 and trace.n_invalid_calls == 0,
                   "acceptable": float(reward) >= thr - 1e-9,
                   "info": {k: v for k, v in (info or {}).items() if k != "stderr"}},
    }
