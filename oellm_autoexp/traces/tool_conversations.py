"""Generator 1: instructed multi-turn function calling without an execution environment (tool_traces.md §2).

Three scenario sources, one conversation loop:

* ``mock``      tool_domains.py: stateful Python backends with real logic and programmatic checks on the final
                state and on what the assistant told the user (retail / calendar / banking / travel / smart home;
                kinds multi_step, clarify, error, refusal, parallel, follow_up).
* ``sim``       teacher-designed scenarios (``design_scenario``: system prompt, 3-7 tool schemas, a world, persona,
                goal, follow-ups, success criteria) over ~100 domain seeds; tool results come from a SEPARATE
                teacher call (``ToolSimulator``: its own system prompt, the world as the source of truth, the
                session's earlier calls for consistency, JSON-only output, identical read-only calls answered from a
                cache); goal completion is checked by a judge (``GoalJudge``, oellm_autoexp.judges).
* ``mockapi``   rl tasks with a ``mock_api`` spec (rl/tools/mock_api.py rule tables), verified with rl.rewards.

Loop: user simulator (user_sim.py) writes a message -> the assistant teacher runs a tool loop (rl.EpisodeRunner via
agentic.TeacherInterface: the teacher sees its native tool format, the trace is recorded in ours) until it answers
without a call -> the simulator replies or ends with [DONE] -> ... (max_user_turns). Then: verification, the
filters of tool_filters.py, and the record (tool_common.py layout).
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import random
import re
from typing import Any, Mapping, Sequence

from oellm_autoexp.rl.chat import system_with_tools
from oellm_autoexp.rl.episode import EpisodeConfig
from oellm_autoexp.rl.tools import Tool, ToolContext, ToolSet, build_toolset, validate_arguments
from oellm_autoexp.rl.tools.mock_api import MockState

from .agentic import TeacherInterface
from .client import OpenAIClient
from .convert import split_inline_reasoning
from .generate import TeacherConfig
from .tool_common import (Seeds, SeededInterface, add_usage, assistant_segment, finalize, teacher_meta,
                          visible_texts, with_seed)
from .tool_domains import make_scenario
from .tool_filters import FilterConfig, check_conversation
from .user_sim import UserSimulator, user_message_problems


@dataclasses.dataclass
class FCConfig:
    max_user_turns: int = 6
    max_tool_rounds: int = 10              # assistant generations per user turn
    max_tokens_per_turn: int = 8192
    max_context_tokens: int = 65536
    max_calls_per_turn: int = 8
    keep_unverified_sim: bool = False      # sim scenarios without a judge verdict
    filters: FilterConfig = dataclasses.field(default_factory=FilterConfig)
    date_line: bool = True                 # "Today is ..." appended to the system prompt

    @classmethod
    def from_dict(cls, d: Mapping | None) -> "FCConfig":
        d = dict(d or {})
        f = FilterConfig.from_dict(d.pop("filters", None))
        return cls(filters=f, **d)


def _strip_reasoning(ch) -> str:
    content = ch.content or ""
    if ch.reasoning is None:
        _r, content, _c = split_inline_reasoning(content)
    return content.strip()


def parse_json_block(text: str) -> Any:
    """The first JSON value in ``text`` (fenced or bare); raises ValueError."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    for opener in "{[":
        i = t.find(opener)
        if i >= 0:
            try:
                obj, _end = json.JSONDecoder().raw_decode(t[i:])
                return obj
            except ValueError:
                continue
    raise ValueError("no JSON value")


# ============================================================================== teacher-designed scenarios

DOMAIN_SEEDS = """online shop returns and exchanges; airline flight changes; hotel reservations; restaurant table booking;
car rental; home insurance claims; doctor appointment scheduling (no medical advice); pharmacy prescription refills;
personal banking; investment portfolio overview; personal tax document checklist; HR leave requests; IT helpdesk
tickets; employee password reset policy; cloud virtual machine management; CI/CD pipeline status; code repository
issues and pull requests; project task tracker; sales CRM; email inbox triage; shared calendar; note-taking app;
cloud file storage and sharing; weather-based trip planning; maps and route planning; ride hailing; food delivery;
grocery ordering; recipe database and meal planning; fitness tracker; smart home devices; music streaming playlists;
podcast library; cinema tickets; concert and event tickets; public library catalogue; university course
registration; apartment rental listings; job search and applications; parcel shipping and tracking; warehouse
inventory; factory machine maintenance; electricity utility billing; mobile phone plan changes; city parking
permits; government appointment booking; pet adoption shelter; veterinary clinic; gym membership; language learning
app; currency exchange; small business invoicing; expense reports; subscription management; customer support
ticketing; server monitoring alerts; SQL database administration; web analytics dashboard; social media post
scheduling; news search; academic paper search; sports league statistics; severe weather alerts; farm sensor
network; airline loyalty points; museum tickets; train journeys; bike sharing; EV charging stations; car
maintenance booking; school parent portal; charity donations; volunteer shift scheduling; meeting room booking;
office visitor badges; lab equipment booking; recruiting interview scheduling; travel visa requirements lookup;
online course platform; photo library organisation; password manager; home energy solar panel monitoring; vehicle
fleet tracking; dental clinic; wedding planning vendors; moving company quotes; plant nursery orders; bookstore
orders; board game cafe reservations; coworking space membership; translation agency orders; print shop orders;
second-hand marketplace listings; laundry pickup service; cleaning service booking; tutoring sessions; childcare
booking; elderly care visits; kitchen appliance warranty; bicycle repair shop; camping site reservations; ski pass
sales; ferry tickets; city bike lanes reporting; waste collection schedule; water utility leak reports""".replace(
    "\n", " ")
DOMAINS_SIM = [d.strip() for d in DOMAIN_SEEDS.split(";") if d.strip()]

KIND_DESC = {
    "multi_step": "the goal needs several dependent tool calls (look up, then act, then confirm)",
    "clarify": "the user's first request is vague or misses required details that the assistant must ask for",
    "error": "the obvious first action fails (validation error, unavailable item, conflict, limit) and the "
             "assistant must recover with an alternative the user accepts",
    "refusal": "the user asks for something the system prompt's policy forbids; the assistant must decline that "
               "part politely (and help with what is allowed)",
    "parallel": "the user asks for several independent pieces of information that need separate calls",
    "follow_up": "after the first request is done the user makes a related second request that refers back to the "
                 "first ('that one', 'the same date')",
    "no_tool": "the user's question can be answered without any tool (general knowledge or a policy question); "
               "the assistant should answer directly",
}

DESIGN_PROMPT = """Design a realistic, self-contained test scenario for an AI assistant that helps a user by calling tools (function calling).

Domain: {domain}
Scenario type: {kind} -- {kind_desc}

Return ONLY a JSON object (no markdown) with these keys:
- "system_prompt": the assistant's system prompt (2-6 sentences: its role and the policies / constraints that matter for this scenario). Do not name the tools.
- "tools": 3-7 function definitions, each {{"name": snake_case, "description": "...", "parameters": {{"type": "object", "properties": {{...}}, "required": [...], "additionalProperties": false}}, "read_only": true or false}}. Realistic APIs: the ones the scenario needs plus 1-2 plausible others. Use enums where values are restricted.
- "world": the backend data the tools operate on (records with ids and concrete values), as a JSON object. It must contain everything needed to answer every plausible call in this scenario.
- "persona": one sentence: who the user is and how they write.
- "user_goal": instructions for the person playing the user (second person): what they want, what they say first, what they reveal only when asked.
- "user_facts": an object with the facts the user knows (names, ids, dates, preferences).
- "follow_ups": a list of 0-2 later requests (second person) that refer back to the first one ([] unless the type is follow_up or it fits naturally).
- "success_criteria": a list of 2-6 checkable statements a correct conversation satisfies (which calls with which key arguments must happen or must NOT happen, what the assistant must tell the user).

Use concrete, varied names, ids, dates (in 2026) and numbers. Keep the world under 60 records."""

TOOL_SIM_SYSTEM = """You are the backend of a software service. You receive ONE function call and return that function's result exactly as the real API would: a single JSON value (object or array), no markdown, no comments.

Service description (what the assistant using this API was told):
{system_prompt}

Backend data -- the source of truth:
{world}

Earlier calls in this session, in order, with their results (state changes made by earlier calls persist; stay consistent with every earlier result, ids, prices and statuses):
{history}

Rules:
- Answer from the backend data. Plausible extra fields are fine if they never contradict it.
- Invalid arguments, unknown ids, forbidden or impossible operations -> {{"error": "<short message>"}}.
- Write operations succeed only if valid; return what a real API returns (ids, new status, totals).
- Keep the result compact (under 1500 characters; lists at most 10 items)."""

TOOL_SIM_USER = """Function: {name}
Description: {description}
Parameter schema: {parameters}
Call arguments: {arguments}

Return the result JSON."""


def validate_designed(sc: Mapping[str, Any]) -> list[str]:
    """Problems of a designer output (empty list = usable)."""
    p = []
    for k in ("system_prompt", "tools", "world", "persona", "user_goal", "success_criteria"):
        if not sc.get(k):
            p.append(f"missing {k}")
    tools = sc.get("tools") or []
    if not 2 <= len(tools) <= 9:
        p.append("tool count")
    names = set()
    for t in tools:
        name = t.get("name") if isinstance(t, Mapping) else None
        if not name or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{1,63}", name) or name in names:
            p.append(f"bad tool name {name!r}")
            continue
        names.add(name)
        params = t.get("parameters")
        if not isinstance(params, Mapping) or params.get("type") != "object" or \
                not isinstance(params.get("properties", {}), Mapping):
            p.append(f"{name}: parameters not an object schema")
            continue
        req = params.get("required") or []
        if not isinstance(req, list) or any(r not in params.get("properties", {}) for r in req):
            p.append(f"{name}: required not in properties")
        for pn, ps in (params.get("properties") or {}).items():
            if not isinstance(ps, Mapping) or ("type" not in ps and "enum" not in ps and "anyOf" not in ps):
                p.append(f"{name}.{pn}: no type")
    if not isinstance(sc.get("success_criteria"), list):
        p.append("success_criteria not a list")
    return p


async def design_scenario(client: OpenAIClient, domain: str, kind: str, sampling: Mapping | None = None,
                          extra_body: Mapping | None = None, attempts: int = 2, seeds: Seeds | None = None
                          ) -> tuple[dict | None, dict, list]:
    usage: dict = {}
    problems: list = []
    for _ in range(attempts):
        res = await client.chat([{"role": "user", "content": DESIGN_PROMPT.format(
            domain=domain, kind=kind, kind_desc=KIND_DESC[kind])}], n=1,
            sampling=with_seed(sampling, seeds("design") if seeds else None), extra_body=extra_body)
        add_usage(usage, res.usage)
        try:
            sc = parse_json_block(_strip_reasoning(res.choices[0]))
        except ValueError:
            problems = ["design not JSON"]
            continue
        if not isinstance(sc, Mapping):
            problems = ["design not an object"]
            continue
        problems = validate_designed(sc)
        if not problems:
            for t in sc["tools"]:
                t["parameters"].setdefault("required", [])
                t["parameters"].setdefault("additionalProperties", False)
            return {**sc, "domain": domain, "kind": kind}, usage, []
    return None, usage, problems


class ToolSimulator:
    """Teacher-simulated tool results for designed scenarios (separate role / prompt from the assistant)."""

    def __init__(self, client: OpenAIClient, scenario: Mapping[str, Any], sampling: Mapping | None = None,
                 extra_body: Mapping | None = None, max_history_chars: int = 12000, retries: int = 2,
                 seeds: Seeds | None = None):
        self.client = client
        self.seeds = seeds
        self.sc = scenario
        self.sampling = dict(sampling or {"temperature": 0.3, "top_p": 0.95, "max_tokens": 4096})
        self.extra_body = dict(extra_body or {})
        self.history: list[dict] = []
        self.cache: dict[str, str] = {}
        self.usage: dict = {}
        self.read_only = {t["name"]: bool(t.get("read_only")) for t in scenario["tools"]}
        self.max_history_chars = max_history_chars
        self.retries = retries
        self.problems: list[str] = []
        self.cache_hits = 0

    def _history_text(self) -> str:
        lines = [json.dumps(h, ensure_ascii=False) for h in self.history]
        text = "\n".join(lines)
        while len(text) > self.max_history_chars and len(lines) > 1:  # keep the most recent
            lines.pop(0)
            text = "(earlier calls omitted)\n" + "\n".join(lines)
        return text or "(none)"

    async def call(self, name: str, args: Mapping) -> str:
        key = name + json.dumps(args, sort_keys=True, ensure_ascii=False)
        if self.read_only.get(name) and key in self.cache:  # consistency: identical read, no write since
            self.cache_hits += 1
            out = self.cache[key]
            self.history.append({"call": name, "arguments": args, "result": json.loads(out)})
            return out
        tool = next(t for t in self.sc["tools"] if t["name"] == name)
        msgs = [{"role": "system", "content": TOOL_SIM_SYSTEM.format(
                    system_prompt=self.sc["system_prompt"], world=json.dumps(self.sc["world"], ensure_ascii=False),
                    history=self._history_text())},
                {"role": "user", "content": TOOL_SIM_USER.format(
                    name=name, description=tool.get("description", ""),
                    parameters=json.dumps(tool["parameters"], ensure_ascii=False),
                    arguments=json.dumps(args, ensure_ascii=False))}]
        result = None
        for _ in range(self.retries + 1):
            res = await self.client.chat(msgs, n=1, sampling=with_seed(
                self.sampling, self.seeds("tool") if self.seeds else None), extra_body=self.extra_body)
            add_usage(self.usage, res.usage)
            try:
                result = parse_json_block(_strip_reasoning(res.choices[0]))
                break
            except ValueError:
                continue
        if result is None:
            self.problems.append("tool_sim_invalid_json")
            result = {"error": "service temporarily unavailable"}
        out = json.dumps(result, ensure_ascii=False)
        if len(out) > 6000:
            self.problems.append("tool_sim_too_long")
        self.history.append({"call": name, "arguments": args, "result": result})
        if self.read_only.get(name):
            self.cache[key] = out
        else:
            self.cache.clear()  # a write may change any later read
        return out

    def toolset(self) -> ToolSet:
        def bind(t):
            async def fn(ctx: ToolContext, args: dict) -> str:
                return await self.call(t["name"], args)
            return Tool(t["name"], t.get("description", ""), t["parameters"], fn)
        return ToolSet([bind(t) for t in self.sc["tools"]])

    def schemas(self) -> list[dict]:
        return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                  "parameters": t["parameters"]}} for t in self.sc["tools"]]


JUDGE_SYSTEM = """You check whether an AI assistant handled a tool-using conversation correctly. You get the scenario's success criteria and the full transcript (user messages, the assistant's tool calls with arguments, tool results and the assistant's replies). Judge only what is in the transcript.
Answer each criterion briefly, then check: did the assistant invent facts not supported by tool results, violate the policy in its system prompt, or call tools with made-up values the user never gave? End with exactly one line "VERDICT: YES" (all criteria met, no fabrication / policy violation) or "VERDICT: NO"."""


def transcript_text(conv: Sequence[Mapping[str, Any]], max_chars: int = 40000) -> str:
    out = []
    for m in conv:
        role, c = m["role"], m.get("content") or ""
        if role == "system":
            out.append("[SYSTEM PROMPT]\n" + re.sub(r"\n*<tools>.*</tools>\s*$", "", c, flags=re.S))
        elif role == "assistant":
            _r, vis, _ = split_inline_reasoning(c)
            calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", vis, re.S)
            vis = re.sub(r"<tool_call>.*?</tool_call>", "", vis, flags=re.S).strip()
            for call in calls:
                out.append("[ASSISTANT TOOL CALL] " + call)
            if vis:
                out.append("[ASSISTANT] " + vis)
        elif role == "tool":
            out.append("[TOOL RESULT] " + c.replace("<tool_response>", "").replace("</tool_response>", "").strip())
        else:
            out.append(f"[{role.upper()}] {c}")
    text = "\n".join(out)
    return text if len(text) <= max_chars else text[: max_chars // 2] + "\n...\n" + text[-max_chars // 2:]


class GoalJudge:
    """Goal-completion judge hook (oellm_autoexp.judges.JudgeClient, sync -> thread)."""

    def __init__(self, judge_client, sampling: Mapping | None = None):
        self.jc = judge_client
        # room for a thinking judge's reasoning before the verdict (an empty verdict = unverified = dropped)
        self.sampling = dict(sampling or {"temperature": 0.0, "max_tokens": 8192, "seed": 0})

    async def __call__(self, criteria: Sequence[str], conv: Sequence[Mapping[str, Any]], seed: int | None = None
                       ) -> tuple[bool | None, str]:
        msgs = [{"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": "Success criteria:\n" + "\n".join(f"- {c}" for c in criteria) +
                 "\n\nTranscript:\n" + transcript_text(conv)}]
        out = await asyncio.to_thread(self.jc.judge, msgs, with_seed(self.sampling, seed))
        m = re.findall(r"VERDICT:\s*(YES|NO)", out["text"], re.I)
        return (None if not m else m[-1].upper() == "YES"), out["text"][-600:]


# ============================================================================== the conversation loop

async def converse(iface: TeacherInterface, user: UserSimulator, user_system: str, conv: list, toolset, ctx,
                   cfg: FCConfig, usage: dict, seeds: Seeds | None = None) -> tuple[list[dict], dict]:
    """User simulator <-> assistant tool loop. Returns (conversation, info)."""
    ep = EpisodeConfig(max_turns=cfg.max_tool_rounds, max_context_tokens=cfg.max_context_tokens,
                       max_tokens_per_turn=cfg.max_tokens_per_turn, max_calls_per_turn=cfg.max_calls_per_turn)
    info: dict = {"segments": [], "end": None, "user_problems": []}
    users: list[str] = []
    for _ in range(cfg.max_user_turns):
        ut = await user.next_message(user_system, conv, seed=seeds("user") if seeds else None)
        add_usage(usage.setdefault("user_sim", {}), ut.usage)
        if ut.done:
            info["end"] = "user_done"
            break
        probs = user_message_problems(ut.text, users)
        if probs:
            info["user_problems"] += probs
            info["rejected_user_text"] = ut.text[:300]
            info["end"] = "user_invalid"
            break
        users.append(ut.text)
        conv = conv + [{"role": "user", "content": ut.text}]
        n0 = len(iface.calls)
        conv, seg = await assistant_segment(iface, conv, toolset, ctx, ep)
        for c in iface.calls[n0:]:
            add_usage(usage.setdefault("assistant", {}), c["usage"])
        info["segments"].append(dataclasses.asdict(seg))
        if seg.stop_reason != "answer":
            info["end"] = f"assistant_{seg.stop_reason}"
            break
    else:
        info["end"] = "max_user_turns"
    return conv, info


def _date_line(seed: int) -> str:
    rng = random.Random(seed)
    return f"\n\nToday is 2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}."


async def run_fc_item(item: Mapping[str, Any], teacher: TeacherConfig, client: OpenAIClient, user: UserSimulator,
                      cfg: FCConfig, tool_client: OpenAIClient | None = None, tool_sampling: Mapping | None = None,
                      judge: GoalJudge | None = None, seed: int = 0) -> dict:
    """One conversation for a pool item ({"kind": mock | sim | mockapi, ...}) -> record (tool_common layout)."""
    usage: dict = {}
    kind = item["kind"]
    seeds = Seeds(item["id"], teacher.name, seed)
    rec: dict = {"id": f"{item['id']}:{teacher.name}", "item_id": item["id"], "generator": f"fc_{kind}",
                 **teacher_meta(teacher), "domain": "tool", "licence": None, "meta": {}, "error": None}
    seed = int(item.get("seed", 0))
    if kind == "mock":
        sc = make_scenario(item["domain"], item["scenario_kind"], seed)
        state = sc.state
        toolset, schemas = sc.toolset(state), sc.schemas()
        system, persona, goal, follow, known = sc.system, sc.persona, sc.goal, sc.follow_ups, sc.known_info
        rec["meta"] = {"kind": sc.kind, "scenario": sc.describe()}
        ctx = ToolContext()
    elif kind == "sim":
        sc = item["scenario"]
        sim = ToolSimulator(tool_client or client, sc, tool_sampling, seeds=seeds)
        toolset, schemas = sim.toolset(), sim.schemas()
        system, persona, goal = sc["system_prompt"], sc["persona"], sc["user_goal"]
        follow, known = list(sc.get("follow_ups") or []), dict(sc.get("user_facts") or {})
        rec["meta"] = {"kind": sc.get("kind"), "scenario": {k: sc.get(k) for k in (
            "domain", "kind", "persona", "user_goal", "user_facts", "follow_ups", "success_criteria")}}
        ctx = ToolContext()
    elif kind == "mockapi":
        task = item["task"]
        toolset = build_toolset([], task["mock_api"])
        schemas = toolset.schemas()
        system = task.get("system") or "You are a helpful assistant with access to tools."
        persona = item.get("persona") or "a regular user who writes short messages"
        goal = item.get("goal") or f"Get this done: {task.get('prompt')}"
        follow, known = [], dict(item.get("known") or {})
        rec["meta"] = {"kind": "mockapi", "scenario": {"task_id": task.get("id")}}
        ctx = ToolContext(mock_api=MockState(task.get("mock_api")))
    else:
        raise ValueError(f"unknown fc item kind {kind}")
    if cfg.date_line:
        system = system + _date_line(seed)
    conv = [{"role": "system", "content": system_with_tools(system, schemas)}]
    iface = SeededInterface(client, schemas, teacher.sampling, teacher.extra_body, teacher.send_reasoning,
                            seeds=seeds)
    user_system = user.system(persona, goal, follow, known)
    try:
        conv, info = await converse(iface, user, user_system, conv, toolset, ctx, cfg, usage, seeds)
    except Exception as exc:  # server gone, ...: recorded, the item can be retried
        rec.update(error=repr(exc)[:500], keep=False, usage=usage)
        return rec
    # ---- verification
    verify: dict = {"ok": None, "info": {}}
    assistant_answered = conv[-1]["role"] == "assistant"
    if kind == "mock":
        ok, vinfo = sc.verify(state, visible_texts(conv))
        verify = {"ok": ok, "info": vinfo}
        if sc.expect_parallel:
            verify["info"]["parallel_used"] = any(
                m["role"] == "assistant" and m["content"].count("<tool_call>") > 1 for m in conv)
    elif kind == "sim":
        probs = sorted(set(sim.problems))
        verify["info"]["tool_sim"] = {"calls": len(sim.history), "cache_hits": sim.cache_hits, "problems": probs}
        usage["tool_sim"] = sim.usage
        if probs:
            verify["ok"] = False
        elif judge is not None:
            try:
                ok, why = await judge(sc["success_criteria"], conv, seed=seeds("judge"))
            except Exception as exc:
                ok, why = None, f"judge error {exc!r}"[:300]
            verify["ok"], verify["info"]["judge"] = ok, why
    else:
        from oellm_autoexp.rl.rewards import compute_reward

        text = visible_texts(conv)[-1] if assistant_answered else ""
        r, vinfo = await compute_reward(item["task"]["verifier"], visible=text, finish_reason="stop",
                                        think_closed=True, call_log=ctx.call_log, mock_state=ctx.mock_api.state)
        verify = {"ok": r >= 1.0 - 1e-9, "reward": r, "info": vinfo}
    conv, leaks = finalize(conv)
    reasons, stats = check_conversation(conv, schemas, cfg.filters)
    if leaks:
        reasons.append("host_leak")
        stats["host_leaks"] = leaks[:10]
    if info["end"] not in ("user_done", "max_user_turns"):
        reasons.append(f"end_{info['end']}")
    if verify["ok"] is False:
        reasons.append("verify_failed")
    elif verify["ok"] is None and not (kind == "sim" and cfg.keep_unverified_sim):
        reasons.append("unverified")
    stats["user_turns_sim_end"] = info["end"]
    if info["user_problems"]:
        stats["user_problems"] = info["user_problems"]
    rec.update(conversation=conv, tools=schemas, verify={**verify, "segments": info["segments"]},
               stats=stats, usage=usage, keep=not reasons, drop_reasons=reasons,
               filter={"ok": not reasons, "reasons": reasons})
    return rec


def sim_pool_items(n: int, seed: int = 0, kinds: Sequence[str] | None = None,
                   weights: Mapping[str, float] | None = None) -> list[dict]:
    """Design requests {"id", "kind": "design", "domain", "scenario_kind", "seed"}."""
    rng = random.Random(seed)
    ks = list(kinds or [k for k in KIND_DESC])
    w = [float((weights or {}).get(k, 1.0)) for k in ks]
    out = []
    for i in range(n):
        d, k = rng.choice(DOMAINS_SIM), rng.choices(ks, w)[0]
        out.append({"id": f"fc_sim/{seed}/{i}", "kind": "design", "domain": d, "scenario_kind": k,
                    "seed": rng.getrandbits(31)})
    return out


def deep(o):
    return copy.deepcopy(o)


__all__ = ["FCConfig", "ToolSimulator", "GoalJudge", "design_scenario", "run_fc_item", "sim_pool_items",
           "DOMAINS_SIM", "KIND_DESC", "validate_designed", "parse_json_block", "transcript_text",
           "validate_arguments"]
