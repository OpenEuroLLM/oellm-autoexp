"""Family 5: error recovery and plan-then-execute (session_families.md §3.5; blind_spots.md failure classes "no
recovery after errors" and "planning error").

* **Injected faults** (``plan: none``): a conversation over a designed API (family 4) or one of the five hand-written
  mock domains (``base: mock``), where a :class:`FaultInjector` makes some tool calls fail the way real services
  fail: timeouts / connection resets / 503 / 429 (not executed), 409 conflicts on writes (not executed, re-read and
  retry), truncated output of read-only calls (executed, the JSON is cut off). Deterministic per (item, call). At
  least one fault per conversation; at most two in a row per tool. Kept: the final state check passes AND a fault
  happened AND a later successful call followed it (the assistant retried or worked around it).
* **plan_execute**: one complete request; the assistant writes the whole call plan (``$N.field`` references to
  earlier results) without executing anything; the plan runs in the sandbox, the check decides; the execution log
  comes back as the next user turn and the assistant reports the outcome.
* **plan_repair**: as plan_execute, but execution stops at an injected failure of a write step; the assistant gets the
  log (steps done, the error) and writes a plan for the rest, which runs from the current state; the check decides.

The planning domains are teacher-designed service APIs (never the capeval project-management API; tool-name
overlap and domain words are rejected in family 4's validation), so the capeval planning split stays held out.
"""

from __future__ import annotations

import json
import re
from typing import Mapping

from oellm_autoexp.traces.schema import stable_hash

from .common import drop_record, finish, usage_tool_format

GEN = "sess_recovery"

PLAN_PART = """
8. <plan_request>one complete message from the user that contains every fact needed (names, ids, dates and the
   concrete choice, e.g. the exact slot / item id rather than "the cheapest one"), gives any confirmation the policy
   requires up front, and asks for the job to be done in one go -- so the whole job can be planned as a fixed
   sequence of calls without seeing any results</plan_request>"""

PLAN_INSTRUCTION = (
    "Please don't call any tools right now. Write out the full sequence of API calls that gets this done; it will be "
    "run later exactly as written, and you won't see any results in between. Put it inside <plan></plan> as a JSON "
    "array of {\"tool\": ..., \"args\": {...}} objects. When a call needs a value returned by an earlier call, write "
    "the string \"$N.field\" (N = the 1-based position of that earlier call; use dots for nested fields). Use only "
    "the tools you have. Everything in my request is confirmed and authorized, so include every step.")

REPAIR = ("The plan was executed and stopped at step {k} ({tool}): {error}\nSteps 1-{done} were executed with these "
          "results:\n{log}\n\nPlease write a plan for the remaining work only, in the same format (number the new steps "
          "from 1; use the values above directly where you need them).")
REPORT = ("The plan was executed. Results:\n{log}\n\nPlease tell me briefly what was done and anything I should "
          "know.")

FAULTS = {
    # kind: (executes the call?, message, raise as tool error?)
    "timeout": (False, "request timed out after 30 s; the operation was not performed", True),
    "connection_reset": (False, "connection reset by peer", True),
    "server_error": (False, '{"error": "Service temporarily unavailable", "status": 503}', False),
    "rate_limit": (False, '{"error": "Too many requests", "status": 429, "retry_after_s": 2}', False),
    "stale_read": (False, '{"error": "Conflict: the record changed since it was read. Fetch it again and retry.", '
                          '"status": 409}', False),
    "truncated_output": (True, "", False),
}


class FaultInjector:
    """Wraps a ToolSet: call i of the conversation fails with one of ``kinds`` when
    hash(key, i) < rate (or when it is the first write call and nothing failed yet); <= 2 faults in a row per tool."""

    def __init__(self, key: str, kinds, rate: float, read_only: Mapping[str, bool]):
        self.key, self.kinds, self.rate = key, list(kinds) or ["server_error"], float(rate)
        self.read_only = dict(read_only)
        self.i = 0
        self.log: list[dict] = []
        self.streak: dict[str, int] = {}

    def _pick(self, tool: str) -> str | None:
        self.i += 1
        if self.streak.get(tool, 0) >= 2:
            return None
        u = (stable_hash(self.key, "fault", self.i) % 10_000) / 10_000
        forced = not any(e["fault"] for e in self.log) and not self.read_only.get(tool, False) and self.i >= 2
        if u >= self.rate and not forced:
            return None
        kinds = [k for k in self.kinds if k != "truncated_output" or self.read_only.get(tool, False)]
        if not self.read_only.get(tool, False):
            kinds = [k for k in kinds if FAULTS[k][0] is False] or ["server_error"]
        return kinds[stable_hash(self.key, "kind", self.i) % len(kinds)] if kinds else None

    def wrap(self, toolset):
        from oellm_autoexp.rl.tools import Tool, ToolError

        for name, t in list(toolset.tools.items()):
            def fn(ctx, args, _t=t, _name=name):
                async def run():
                    kind = self._pick(_name)
                    if kind is None:
                        self.streak[_name] = 0
                        out = _t.fn(ctx, args)
                        out = await out if hasattr(out, "__await__") else out
                        self.log.append({"i": self.i, "tool": _name, "fault": None})
                        return out
                    self.streak[_name] = self.streak.get(_name, 0) + 1
                    executes, msg, as_error = FAULTS[kind]
                    self.log.append({"i": self.i, "tool": _name, "fault": kind})
                    if executes:
                        out = _t.fn(ctx, args)
                        out = await out if hasattr(out, "__await__") else out
                        s = str(out)
                        return s[: max(8, int(len(s) * 0.55))]
                    if as_error:
                        raise ToolError(msg)
                    return msg
                return run()
            toolset.tools[name] = Tool(name, t.description, t.parameters, fn)
        return toolset

    def recovered(self) -> bool:
        """A fault happened and a later call (any tool) succeeded."""
        first = next((k for k, e in enumerate(self.log) if e["fault"]), None)
        return first is not None and any(e["fault"] is None for e in self.log[first + 1:])


# ------------------------------------------------------------------------------------------------ planning


def parse_plan(text: str) -> list[dict] | None:
    m = list(re.finditer(r"<plan>\s*(.*?)\s*(?:</plan>|\Z)", text or "", re.S))
    cands = [m[-1].group(1)] if m else []
    cands += [x.group(1) for x in re.finditer(r"```(?:json)?\s*(\[.*?\])\s*```", text or "", re.S)][::-1]
    for c in cands:
        try:
            obj, _ = json.JSONDecoder().raw_decode(c.strip().strip("`"))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list) and all(isinstance(s, dict) for s in obj):
            return [{"tool": s.get("tool") or s.get("name"), "args": s.get("args") or s.get("arguments") or {}}
                    for s in obj]
    return None


def _log_text(log: list[dict], upto: int | None = None) -> str:
    rows = log if upto is None else log[:upto]
    return "\n".join(f"{i}. {e.get('tool')} -> {json.dumps(e.get('out'), ensure_ascii=False, default=str)[:400]}"
                     for i, e in enumerate(rows, 1)) or "(none)"


async def run_planning(d, item: Mapping, ctx, cfg, kind: str, design_usage: Mapping) -> dict:
    """plan_execute / plan_repair over a validated design -> tool record (conversation without tool calls)."""
    from oellm_autoexp.rl.chat import system_with_tools
    from oellm_autoexp.traces.tool_common import Seeds, add_usage, finalize, with_seed
    from oellm_autoexp.traces.agentic import render_assistant, to_openai_messages
    from oellm_autoexp.traces.tool_filters import check_conversation
    from oellm_autoexp.traces.tool_conversations import FCConfig

    from .apidomain import ApiEnv, mention_failures, schemas_of
    from .common import tool_teacher

    teacher = tool_teacher(ctx.teacher, cfg.client_config)
    seeds = Seeds(item["id"], teacher.name, int(ctx.seed), "plan")
    usage: dict = {}
    rec: dict = {"id": f"{item['id']}:{teacher.name}:{int(ctx.seed)}", "item_id": item["id"], "generator": GEN,
                 "teacher": teacher.name, "repo": teacher.repo, "revision": teacher.revision,
                 "sampling": teacher.sampling, "domain": "tool", "licence": None, "error": None,
                 "meta": {"kind": kind, "family": GEN, "plan_kind": kind, "service": item["facets"]["service"],
                          "tools_designed": [t["name"] for t in d.tools]}}
    request = str(d.scenario.get("plan_request") or "").strip()
    if not request:
        return drop_record(GEN, item, ["design_invalid:plan_request"], design_usage)
    schemas = schemas_of(d.tools)
    conv = [{"role": "system", "content": system_with_tools(d.system, schemas)},
            {"role": "user", "content": request + "\n\n" + PLAN_INSTRUCTION}]

    async def say() -> tuple[dict, str]:
        # the tools go natively (the template renders them as in the system turn; to_openai_messages strips our
        # <tools> block). No tool_choice "none": vLLM then leaves the tools out of the prompt. A reply that calls
        # tools instead of writing a plan is dropped.
        res = await ctx.teacher.client.chat(to_openai_messages(conv, teacher.send_reasoning), n=1,
                                            sampling=with_seed(teacher.sampling, seeds("assistant")), tools=schemas,
                                            extra_body=teacher.extra_body)
        add_usage(usage.setdefault("assistant", {}), res.usage)
        ch = res.choices[0]
        if ch.tool_calls:
            reasons.append("no_proposal:tool_call")
        return {"role": "assistant", "content": render_assistant(ch.content, ch.reasoning, [])}, ch.content or ""

    env = ApiEnv(d, cfg.sandbox, cfg.call_timeout_s)
    reasons: list[str] = []
    fails: list = []
    try:
        init = await env.host("init")
        if init.get("fatal"):
            raise RuntimeError(f"init failed: {init['fatal']}")
        msg, text = await say()
        conv.append(msg)
        plan = parse_plan(text) if not reasons else None
        if not plan and not reasons:
            reasons.append("no_proposal")
            rec["meta"]["text_tail"] = text[-600:]
        else:
            repair_at = None
            if kind == "plan_repair":
                writes = [i for i, s in enumerate(plan) if not next((t["read_only"] for t in d.tools
                                                                    if t["name"] == s["tool"]), True)]
                writes = writes or ([len(plan) - 1] if len(plan) >= 2 else [])
                repair_at = writes[stable_hash(item["id"], "repair") % len(writes)] if writes else None
                if repair_at is None:
                    reasons.append("no_task:repair")
            if not reasons:
                head = plan if repair_at is None else plan[:repair_at]
                ran = await env.host("plan", {"plan": head, "commit": True, "transcript": ""})
                if ran.get("internal") or ran.get("fatal"):
                    reasons.append("solution_failed:api_internal_error")
                log = ran.get("log") or []
                if repair_at is None:
                    conv.append({"role": "user", "content": REPORT.format(log=_log_text(log))})
                else:
                    step = plan[repair_at]
                    err = FAULTS[stable_hash(item["id"], "rkind") % 2 and "server_error" or "timeout"][1]
                    conv.append({"role": "user", "content": REPAIR.format(k=repair_at + 1, tool=step["tool"],
                                                                          error=err, done=repair_at,
                                                                          log=_log_text(log))})
                    msg2, text2 = await say()
                    conv.append(msg2)
                    plan2 = parse_plan(text2) if not reasons else None
                    if not plan2 and not reasons:
                        reasons.append("no_proposal")
                    else:
                        ran2 = await env.host("plan", {"plan": plan2, "commit": True, "from_current": True})
                        if ran2.get("internal") or ran2.get("fatal"):
                            reasons.append("solution_failed:api_internal_error")
                        conv.append({"role": "user", "content": REPORT.format(log=_log_text(ran2.get("log") or []))})
                if not reasons:
                    msg3, _ = await say()
                    conv.append(msg3)
                    transcript = "\n".join(m["content"] for m in conv if m["role"] == "assistant")
                    chk = await env.host("check", {"transcript": transcript})
                    fails = list(chk.get("failures") or []) if not chk.get("fatal") else ["check failed"]
                    fails += mention_failures(d, transcript)
                    if fails:
                        reasons.append("verify_failed")
                rec["meta"]["plan_len"] = len(plan)
                rec["meta"]["repair_at"] = repair_at
    except Exception as exc:  # noqa: BLE001
        env.close()
        rec.update(error=f"{type(exc).__name__}: {str(exc)[:400]}", keep=False, usage=usage,
                   drop_reasons=["exception"])
        return finish(rec, item, design_usage)
    env.close()
    conv, leaks = finalize(conv)
    fl = FCConfig.from_dict(cfg.fc).filters
    import dataclasses

    filt, stats = check_conversation(conv, schemas, dataclasses.replace(fl, min_assistant_turns=1))
    reasons += [r for r in filt if r not in ("assistant_turns",)]
    if leaks:
        reasons.append("host_leak")
    rec.update(conversation=conv, tools=schemas, verify={"ok": not fails and not reasons, "failures": fails[:5]},
               stats=stats, usage=usage, keep=not reasons, drop_reasons=reasons,
               filter={"ok": not filt, "reasons": filt})
    return finish(rec, item, design_usage, opening=request[:300])


# ------------------------------------------------------------------------------------------------ mock base


async def run_mock(item: Mapping, ctx, cfg) -> dict:
    """A hand-written mock domain (tool_domains.py) conversation with injected faults."""
    from oellm_autoexp.rl.chat import system_with_tools
    from oellm_autoexp.rl.tools import ToolContext
    from oellm_autoexp.traces.tool_common import Seeds, SeededInterface, finalize
    from oellm_autoexp.traces.tool_conversations import FCConfig, _date_line, converse, visible_texts
    from oellm_autoexp.traces.tool_domains import DOMAINS, KINDS, make_scenario
    from oellm_autoexp.traces.tool_filters import check_conversation

    from .common import tool_teacher, user_simulator

    h = stable_hash(item["id"], "mock")
    doms = sorted(DOMAINS)
    kinds = [k for k in KINDS if k != "refusal"]
    sc = None
    for t in range(8):
        sc = make_scenario(doms[(h + t) % len(doms)], kinds[(h // 7 + t) % len(kinds)], (h >> 8) % 2_000_000_000)
        if sc is not None:
            break
    if sc is None:
        return drop_record(GEN, item, ["no_task:mock"], {})
    teacher = tool_teacher(ctx.teacher, cfg.client_config)
    fcfg = FCConfig.from_dict(cfg.fc)
    seeds = Seeds(item["id"], teacher.name, int(ctx.seed))
    state = sc.state
    read_only = {t.name: not t.writes for t in sc.tools}
    inj = FaultInjector(item["id"], item["facets"]["faults"], cfg.fault_rate, read_only)
    toolset = inj.wrap(sc.toolset(state))
    schemas = sc.schemas()
    conv = [{"role": "system", "content": system_with_tools(sc.system + (_date_line((h >> 3) % 100000)
                                                                         if fcfg.date_line else ""), schemas)}]
    iface = SeededInterface(ctx.teacher.client, schemas, teacher.sampling, teacher.extra_body, teacher.send_reasoning,
                            seeds=seeds)
    from .common import noisy_user

    user = noisy_user(user_simulator(ctx.aux), ctx, str(item["id"]), (item.get("facets") or {}).get("lang"))
    usage: dict = {}
    rec: dict = {"id": f"{item['id']}:{teacher.name}:{int(ctx.seed)}", "item_id": item["id"], "generator": GEN,
                 "teacher": teacher.name, "domain": "tool", "error": None,
                 "meta": {"kind": "faults_mock", "family": GEN, "mock": sc.describe()}}
    try:
        conv, info = await converse(iface, user, user.system(sc.persona, sc.goal, sc.follow_ups, sc.known_info), conv,
                                    toolset, ToolContext(), fcfg, usage, seeds)
    except Exception as exc:  # noqa: BLE001
        rec.update(error=f"{type(exc).__name__}: {str(exc)[:400]}", keep=False, usage=usage,
                   drop_reasons=["exception"])
        return finish(rec, item, {})
    ok, vinfo = sc.verify(state, visible_texts(conv))
    if getattr(user, "meta", None):                     # generation-time typo noise (common.NoisyUser)
        rec["meta"]["user_noise"] = user.meta
    return _finish_faults(rec, item, conv, schemas, fcfg, usage, info, ok, vinfo.get("failed"), inj, {})


def _finish_faults(rec, item, conv, schemas, fcfg, usage, info, ok, failed, inj: FaultInjector, design_usage):
    from oellm_autoexp.traces.tool_common import finalize
    from oellm_autoexp.traces.tool_filters import check_conversation

    conv, leaks = finalize(conv)
    reasons, stats = check_conversation(conv, schemas, fcfg.filters)
    reasons = [r for r in reasons if r != "tool_errors"]       # the injected errors are the point
    if leaks:
        reasons.append("host_leak")
    if info["end"] not in ("user_done", "max_user_turns"):
        reasons.append(f"end_{info['end']}")
    if not ok:
        reasons.append("verify_failed")
    faults = [e for e in inj.log if e["fault"]]
    if not faults:
        reasons.append("no_task:no_fault")
    elif not inj.recovered():
        reasons.append("verify_failed:no_recovery")
    stats["faults"] = [e["fault"] for e in faults]
    rec.update(conversation=conv, tools=schemas, verify={"ok": ok, "failures": (failed or [])[:5],
                                                         "segments": info["segments"], "fault_log": inj.log[:40]},
               stats=stats, usage=usage, keep=not reasons, drop_reasons=reasons,
               filter={"ok": not reasons, "reasons": reasons})
    return finish(rec, item, design_usage, opening=(next((m["content"] for m in conv if m["role"] == "user"), ""))[:300])


# ------------------------------------------------------------------------------------------------ entry


async def run_item(item: Mapping, ctx, cfg) -> dict:
    from . import apidomain as ad

    f = item["facets"]
    if f.get("base") == "mock" and f.get("plan") in (None, "none"):
        return await run_mock(item, ctx, cfg)
    plan_kind = f.get("plan") or "none"
    scen = "multi_step" if plan_kind != "none" else ("multi_step", "follow_up", "error")[
        stable_hash(item["id"], "scn") % 3]
    it = {**item, "facets": {**f, "scenario": scen, "size": "5-7 tools"}}

    from .common import parse_tag

    def extra(d, text):
        if plan_kind != "none":
            d.scenario["plan_request"] = parse_tag(text, "plan_request") or ""

    d, why, info, u = await ad.design_validated(it, ctx, cfg, scen, PLAN_PART if plan_kind != "none" else "", extra)
    if d is None:
        return drop_record(GEN, item, [why], usage_tool_format(u), validation=info)
    if plan_kind != "none":
        rec = await run_planning(d, it, ctx, cfg, plan_kind, usage_tool_format(u))
        rec.setdefault("meta", {})["validation"] = info
        return rec
    inj = FaultInjector(item["id"], f["faults"], cfg.fault_rate, {t["name"]: t["read_only"] for t in d.tools})
    rec = await ad.converse_api(d, it, ctx, cfg, gen=GEN, wrap=inj.wrap, design_usage=usage_tool_format(u),
                                extra_meta={"validation": info})
    if rec.get("conversation"):
        dr = [r for r in rec.get("drop_reasons") or [] if r != "tool_errors"]
        faults = [e for e in inj.log if e["fault"]]
        if not faults:
            dr.append("no_task:no_fault")
        elif not inj.recovered():
            dr.append("verify_failed:no_recovery")
        rec["drop_reasons"], rec["keep"] = dr, not dr and not rec.get("error")
        rec.setdefault("stats", {})["faults"] = [e["fault"] for e in faults]
        rec.setdefault("verify", {})["fault_log"] = inj.log[:40]
    rec.setdefault("meta", {})["kind"] = "faults_designed"
    return rec


__all__ = ["run_item", "FaultInjector", "parse_plan", "run_planning", "run_mock", "PLAN_INSTRUCTION", "GEN"]
