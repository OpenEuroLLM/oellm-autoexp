"""Generator 2: environment-grounded multi-turn traces (tool_traces.md §3).

The teacher acts inside our RL environments -- real sandboxed fs / bash / python tools, the offline web, the
env verifiers -- through rl.EpisodeRunner and agentic.TeacherInterface (as agentic.py does for single tasks), but
over a SESSION (tool_sessions.py): after the first request is solved and verified, the next request is a follow-up
in the same conversation and the same workspace. The user simulator (optional) rewrites each templated follow-up
into a natural message (must-keep strings checked), and can add one free follow-up at the end (``free_followup``:
judge-gated, since nothing checks it programmatically).

Kept: every segment's verifier = 1.0 (segments without a verifier are covered by the last one), no invalid tool
calls, and the tool_filters.py checks. Episodes with tool errors (failing test runs, wrong paths, tracebacks) that
still end verified are kept and flagged ``recovered`` -- they teach recovery.
"""

from __future__ import annotations

import dataclasses
import os
import random
import shutil
import tarfile
from typing import Any, Mapping

from oellm_autoexp.rl.chat import system_with_tools
from oellm_autoexp.rl.episode import EpisodeConfig
from oellm_autoexp.rl.rewards import compute_reward
from oellm_autoexp.rl.sandbox import Workspace, shared_sandbox
from oellm_autoexp.rl.tools import ToolContext, build_toolset, expand_tool_names

from .agentic import DEFAULT_TOOL_SYSTEM, TeacherInterface
from .client import OpenAIClient
from .generate import TeacherConfig
from .tool_common import Seeds, SeededInterface, add_usage, assistant_segment, finalize, teacher_meta
from .tool_conversations import GoalJudge
from .tool_domains import PERSONAS
from .tool_filters import FilterConfig, check_conversation
from .user_sim import UserSimulator, user_message_problems

FREE_GOAL = ("You just got help with your request (see the conversation). Ask ONE natural follow-up about the work "
             "that was done -- e.g. ask why a result is what it is, ask for a short explanation of the fix or the "
             "method, or ask how to check it yourself. Do not ask for anything that needs new files or data. After "
             "the assistant answers, reply with [DONE].")
FREE_CRITERIA = ["The assistant's last reply answers the user's follow-up question correctly and consistently with "
                 "the earlier tool results", "The assistant does not claim actions it did not perform"]


@dataclasses.dataclass
class EnvConfig:
    max_tool_rounds: int = 24               # assistant generations per segment
    max_tokens_per_turn: int = 8192
    max_context_tokens: int = 65536
    max_calls_per_turn: int = 8
    rephrase: bool = True                   # user simulator rewrites templated follow-ups
    free_followup: float = 0.0              # probability of one extra free follow-up (needs a judge to be kept)
    keep_unverified_free: bool = False
    system: str | None = None
    filters: FilterConfig = dataclasses.field(default_factory=lambda: FilterConfig(
        min_assistant_turns=2, max_assistant_turns=48, min_user_turns=2, max_user_turns=6, max_same_call=4,
        max_tool_errors=8))

    @classmethod
    def from_dict(cls, d: Mapping | None) -> "EnvConfig":
        d = dict(d or {})
        base = cls()
        f = dataclasses.replace(base.filters, **(d.pop("filters", None) or {}))
        return cls(filters=f, **d)


def _cleanup(ws: Workspace, paths) -> None:
    for rel in paths or []:
        p = ws.root / rel
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists() or p.is_symlink():
            p.unlink()


async def run_env_session(session: Mapping[str, Any], teacher: TeacherConfig, client: OpenAIClient,
                          cfg: EnvConfig, user: UserSimulator | None = None, sandbox_config: Mapping | None = None,
                          web=None, judge: GoalJudge | None = None, seed: int = 0, wrap_toolset=None) -> dict:
    """``wrap_toolset(toolset, ctx) -> toolset``: optional hook after the workspace exists (fault injection, extra
    sandboxed tools such as MCP servers in the episode workspace; synthgen/sessfam). The toolset is closed at the end."""
    rng = random.Random(f"{session['id']}/{seed}")
    usage: dict = {}
    rec: dict = {"id": f"{session['id']}:{teacher.name}:{seed}", "item_id": session["id"], "generator": "env",
                 **teacher_meta(teacher), "domain": "tool", "licence": None, "error": None,
                 "meta": {"kind": session["family"], "scenario": {"family": session["family"],
                                                                   **(session.get("meta") or {})}}}
    names = expand_tool_names(session.get("tools", ["fs", "exec"]))
    toolset = build_toolset(names, session.get("mock_api"), session.get("mcp"), web=web,
                            browser_spec=session.get("browser"))
    schemas = toolset.schemas()
    sb_cfg = dict(sandbox_config or {})
    # neutral identity inside the sandbox (whoami / $USER / $HOSTNAME); ls -l names are scrubbed afterwards
    sb_cfg["env"] = {"USER": "user", "LOGNAME": "user", "HOSTNAME": "sandbox", **(sb_cfg.get("env") or {})}
    seeds = Seeds(session["id"], teacher.name, seed)
    needs_exec = any(n in toolset for n in ("bash", "python")) or any(
        (s.get("verifier") or {}).get("type") in ("command", "code") for s in session["segments"])
    sandbox = shared_sandbox(sb_cfg) if needs_exec else None
    ws = Workspace.create(sb_cfg.get("workspace_root"), files=(session.get("workspace") or {}).get("files"))
    if (session.get("workspace") or {}).get("archive"):
        with tarfile.open(os.path.expandvars(session["workspace"]["archive"])) as tar:
            tar.extractall(ws.root, filter="data")
    ctx = ToolContext(workspace=ws, sandbox=sandbox, web=web)
    if wrap_toolset is not None:
        toolset = wrap_toolset(toolset, ctx)
        schemas = toolset.schemas()
    system = cfg.system or DEFAULT_TOOL_SYSTEM
    conv: list = [{"role": "system", "content": system_with_tools(system, schemas)}]
    iface = SeededInterface(client, schemas, teacher.sampling, teacher.extra_body, teacher.send_reasoning,
                            seeds=seeds)
    ep = EpisodeConfig(max_turns=cfg.max_tool_rounds, max_context_tokens=cfg.max_context_tokens,
                       max_tokens_per_turn=cfg.max_tokens_per_turn, max_calls_per_turn=cfg.max_calls_per_turn)
    persona = rng.choice(PERSONAS)
    segs: list[dict] = []
    reasons: list[str] = []
    ok = True
    try:
        for i, seg in enumerate(session["segments"]):
            prompt = seg["prompt"]
            rephrased = False
            if i > 0 and user is not None and cfg.rephrase:
                prompt, rephrased, u = await user.rephrase_u(persona, prompt, seg.get("must_keep") or [],
                                                             seed=seeds("user"))
                add_usage(usage.setdefault("user_sim", {}), u)
            conv = conv + [{"role": "user", "content": prompt}]
            n0 = len(iface.calls)
            conv, s = await assistant_segment(iface, conv, toolset, ctx, ep)
            for c in iface.calls[n0:]:
                add_usage(usage.setdefault("assistant", {}), c["usage"])
            row = {**dataclasses.asdict(s), "rephrased": rephrased, "reward": None}
            segs.append(row)
            if s.stop_reason != "answer":
                reasons.append(f"segment_{s.stop_reason}")
                ok = False
                break
            if seg.get("verifier"):
                try:
                    r, info = await compute_reward(seg["verifier"], visible=s.final_text, finish_reason=s.finish,
                                                   think_closed=s.think_closed, workspace=ws, sandbox=sandbox,
                                                   call_log=ctx.call_log, mock_state=None)
                except Exception as exc:
                    r, info = 0.0, {"verifier_error": repr(exc)[:300]}
                row["reward"], row["info"] = float(r), {k: str(v)[:300] for k, v in (info or {}).items()
                                                         if k != "stderr"}
                if r < 1.0 - 1e-9:
                    reasons.append("verify_failed")
                    ok = False
                    break
            _cleanup(ws, seg.get("cleanup"))
        free_ok = None
        if ok and user is not None and rng.random() < cfg.free_followup:
            ut = await user.next_message(user.system(persona, FREE_GOAL), conv, seed=seeds("user"))
            add_usage(usage.setdefault("user_sim", {}), ut.usage)
            prev = [m["content"] for m in conv if m["role"] == "user"]
            if not ut.done and not user_message_problems(ut.text, prev):
                conv2, s = await assistant_segment(iface, conv + [{"role": "user", "content": ut.text}], toolset,
                                                   ctx, ep)
                if s.stop_reason == "answer":
                    if judge is not None:
                        free_ok, why = await judge(FREE_CRITERIA, conv2, seed=seeds("judge"))
                    if free_ok or (free_ok is None and cfg.keep_unverified_free):
                        conv = conv2
                        segs.append({**dataclasses.asdict(s), "free": True, "judge": free_ok})
    except Exception as exc:
        rec.update(error=repr(exc)[:500], keep=False, usage=usage)
        toolset.close()
        ws.cleanup()
        return rec
    toolset.close()
    ws_root = str(ws.root)
    ws.cleanup()
    conv, leaks = finalize(conv, {ws_root: "/workspace"})
    filt, stats = check_conversation(conv, schemas, cfg.filters)
    if leaks:
        filt.append("host_leak")
        stats["host_leaks"] = leaks[:10]
    n_invalid = sum(s.get("invalid_calls", 0) for s in segs)
    if n_invalid:
        filt.append("invalid_calls")
    stats["recovered"] = bool(ok and sum(s.get("tool_errors", 0) for s in segs) > 0)
    stats["segments"] = len(segs)
    reasons += filt
    rec.update(conversation=conv, tools=schemas,
               verify={"ok": ok, "reward": 1.0 if ok else 0.0, "segments": segs},
               stats=stats, usage=usage, keep=not reasons, drop_reasons=reasons,
               filter={"ok": not filt, "reasons": filt})
    return rec


__all__ = ["EnvConfig", "run_env_session"]
_ = OpenAIClient
