"""Agentic capeval tasks: held-out splits of our tool environments and a planning set
(docs/nucleus_hybrid_posttraining/blind_spots.md, todo.md §1.3).

* ``tool_web`` / ``tool_data`` / ``tool_repo`` / ``tool_fs`` / ``tool_browser`` / ``tool_mcp``: one episode per task
  of ``tool_heldout_<family>.jsonl`` (built by ``build_heldout_envs.py``, disjoint from the RL train / val tasks
  and the data-generation items; ids and hashes in ``tool_heldout_split.json``). The episode is the RL one:
  ``oellm_autoexp.rl.episode.EpisodeRunner`` with the task's tools, a local sandbox and the task's verifier
  (``compute_reward``), exactly as ``OellmToolUseAgent.run_task_episode`` does, but Megatron-free: the model turn
  is the capeval ``gen`` (``runner.TurnGen``, token-id completions with the run's template / prefill / mode flag).
  Tool schemas go through the chat template's ``tools`` argument (each model's native tool prompt); Qwen3.5 /
  Qwen4 XML calls are rewritten into our JSON ``<tool_call>`` form before the runner parses them.
* ``planning``: multi-step workflows in a mock project-management API. The model writes the whole plan (a JSON
  list of tool calls, later steps referring to earlier outputs as ``"$<step>.<field>"``) WITHOUT executing it; the
  plan is then executed in the mock world and the final state is checked. Missing / extra / misordered steps vs
  the reference plan are reported (the planning-error class of the failure taxonomy).

Environment (eval node): ``CAPEVAL_SANDBOX_BACKEND`` [auto], ``CAPEVAL_SANDBOX_REQUIRE`` [net,fs],
``CAPEVAL_WORKSPACE_ROOT`` [$TMPDIR], ``CAPEVAL_WEB_STORE`` (overrides a record's ``requires.web_store``),
``OELLM_CHROME_BIN`` (browser).
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .parsers import _xml_call
from .tasks import Request, Task

TOOL_SYSTEM = (  # = oellm_autoexp.rl.agents.DEFAULT_TOOL_SYSTEM (that module needs Megatron)
    "You are a helpful assistant that solves tasks by calling tools. Your working directory "
    "is /workspace. Call tools when you need information or need to act; when the task is "
    "done, reply with your final answer without a tool call. If the task asks for a short "
    "answer, put it in <answer></answer> tags."
)
FAMILIES = ("web", "data", "repo", "fs", "browser", "mcp")
_XML_BLOCK = re.compile(r"<tool_call>\s*(<function=.*?)(?:</tool_call>|\Z)", re.DOTALL)
_TOOL_RESPONSE = re.compile(r"^\s*<tool_response>\n?(.*?)\n?</tool_response>\s*$", re.DOTALL)


def xml_calls_to_json(text: str) -> str:
    """Rewrite ``<tool_call><function=NAME><parameter=P>V</parameter></function></tool_call>`` blocks (Qwen3.5 /
    Qwen4 / Qwen3-Coder) into our ``<tool_call>\\n{"name": ..., "arguments": {...}}\\n</tool_call>`` form."""
    def sub(m: re.Match) -> str:
        obj = _xml_call(m.group(1))
        if obj is None:
            return m.group(0)
        return "<tool_call>\n" + json.dumps(obj, ensure_ascii=False) + "\n</tool_call>"
    return _XML_BLOCK.sub(sub, text) if "<function=" in text else text


@dataclasses.dataclass
class Msg:
    role: str
    content: str


@dataclasses.dataclass
class _Req:
    prompt: list
    generation_args: Any = None


@dataclasses.dataclass
class _Resp:
    response: Msg
    finish_reason: str = "stop"
    token_ids: list | None = None
    prompt_length: int | None = None


def _as_dict(m: Any) -> dict:
    role, content = (m["role"], m["content"]) if isinstance(m, dict) else (m.role, m.content)
    if role == "tool":  # every template wraps tool results itself (ours, Qwen's): pass the bare result
        mm = _TOOL_RESPONSE.match(content or "")
        if mm:
            content = mm.group(1)
    return {"role": role, "content": content}


class GenInterface:
    """The inference interface EpisodeRunner expects, on top of the capeval ``gen``."""

    def __init__(self, gen, tools: list[dict] | None, key: str):
        self.gen, self.tools, self.key = gen, tools, key
        self.turn = 0
        self.completion_tokens = 0

    def prepare_request(self, conversation, generation_args):
        if isinstance(conversation, str):
            conversation = [Msg("user", conversation)]
        return _Req(list(conversation), generation_args)

    async def agenerate(self, request: _Req) -> _Resp:
        ga = request.generation_args
        mt = ga.get("max_tokens") if isinstance(ga, dict) else getattr(ga, "max_tokens", None)
        msgs = [_as_dict(m) for m in request.prompt]
        out = await asyncio.to_thread(self.gen, msgs, self.tools, key=f"{self.key}/{self.turn}", max_tokens=mt)
        self.turn += 1
        self.completion_tokens += int(out.get("completion_tokens") or 0)
        fin = out.get("finish_reason") or "stop"
        return _Resp(Msg("assistant", xml_calls_to_json(out["text"])), "length" if fin == "context" else fin)


def _sandbox_cfg() -> dict:
    req = os.environ.get("CAPEVAL_SANDBOX_REQUIRE", "net,fs")
    return {"backend": os.environ.get("CAPEVAL_SANDBOX_BACKEND", "auto"), "timeout_s": 30, "cpu_time_s": 30,
            "memory_mb": 2048, "require": [x for x in req.split(",") if x],
            "workspace_root": os.environ.get("CAPEVAL_WORKSPACE_ROOT") or os.environ.get("TMPDIR") or None}


def missing_requirements(rec: dict) -> str | None:
    req = rec.get("requires") or {}
    if req.get("web_store"):
        store = os.environ.get("CAPEVAL_WEB_STORE") or req["web_store"]
        if not os.path.exists(store):
            return f"requires the web store {store} (set CAPEVAL_WEB_STORE)"
    if req.get("chrome"):
        from oellm_autoexp.rl.browser.launch import find_binary

        if not find_binary():
            return "requires chrome-headless-shell (set OELLM_CHROME_BIN)"
    return None


def _web_backend(rec: dict):
    store = (rec.get("requires") or {}).get("web_store")
    if not store:
        return None
    from oellm_autoexp.rl.tools.web import make_web_backend

    return make_web_backend(None, os.environ.get("CAPEVAL_WEB_STORE") or store)


async def run_tool_episode(rec: dict, gen, key: str, max_turns: int | None = None,
                           max_tokens_per_turn: int = 8192, max_context_tokens: int = 65536) -> dict:
    """One episode of an RL tool-environment task (OellmToolUseAgent.run_task_episode without Megatron)."""
    from oellm_autoexp.rl.episode import EpisodeConfig, EpisodeRunner
    from oellm_autoexp.rl.mcp import MCPPool
    from oellm_autoexp.rl.rewards import compute_reward
    from oellm_autoexp.rl.sandbox import Workspace, shared_sandbox
    from oellm_autoexp.rl.tools import Tool, ToolContext, ToolError, build_toolset, expand_tool_names
    from oellm_autoexp.rl.tools.mock_api import MockState

    sb_cfg = _sandbox_cfg()
    web = _web_backend(rec)
    names = expand_tool_names(rec.get("tools", ["fs", "exec"]))
    ws = Workspace.create(sb_cfg.get("workspace_root"), files=(rec.get("workspace") or {}).get("files"))
    needs_exec = any(n in names for n in ("bash", "python")) or rec["verifier"].get("type") in (
        "command", "composite") or bool(rec.get("mcp"))
    sandbox = shared_sandbox(sb_cfg) if needs_exec else None
    pool, mcp_unsandboxed = None, False
    toolset = build_toolset([n for n in names if n != "mcp"], rec.get("mock_api"), None, web=web,
                            workspace=ws, browser_spec=rec.get("browser"))
    if rec.get("mcp"):  # started inside the episode sandbox, rooted in the workspace; closed below
        pool = MCPPool(rec["mcp"], sandbox=sandbox, workspace=ws).start()
        if not pool.tools and pool.errors:
            # the sandboxed start stages the module at its HOST path, which a bwrap mount namespace does not
            # show (fine under MN5's rlimit backend); our fs server confines itself to --root, so fall back to
            # an unsandboxed server whose cwd is the workspace
            pool.close()
            pool = MCPPool([{**s, "cwd": str(ws.root)} for s in rec["mcp"]]).start()
            mcp_unsandboxed = True

        def mk(name):
            def fn(ctx, args):
                res = pool.call(name, args)
                if res.get("is_error"):
                    raise ToolError(res["text"])
                return res["text"]
            return fn
        for exposed, (_srv, spec) in pool.tools.items():
            toolset.tools[exposed] = Tool(exposed, spec.description, spec.input_schema, mk(exposed))
    schemas = toolset.schemas()
    msgs = [{"role": "system", "content": rec.get("system", TOOL_SYSTEM)}]
    msgs += [dict(m) for m in rec["messages"]] if rec.get("messages") else [{"role": "user", "content": rec["prompt"]}]
    if msgs[1]["role"] == "system":
        msgs.pop(0)
    conv = [Msg(m["role"], m["content"]) for m in msgs]
    ctx = ToolContext(web=web, mock_api=MockState(rec.get("mock_api")), workspace=ws, sandbox=sandbox)
    iface = GenInterface(gen, schemas, key)
    runner = EpisodeRunner(EpisodeConfig(max_turns=int(rec.get("max_turns") or max_turns or 16),
                                         max_tokens_per_turn=max_tokens_per_turn,
                                         max_context_tokens=max_context_tokens))
    try:
        trace = await runner.run(iface, conv, toolset, ctx, {"max_tokens": max_tokens_per_turn})
        last = trace.responses[-1] if trace.responses else None
        finish = last.finish_reason if last is not None else "length"
        if trace.stop_reason in ("max_turns", "context") and trace.turns and trace.turns[-1].calls:
            finish = "length"
        try:
            reward, info = await compute_reward(rec["verifier"], visible=trace.final_text, finish_reason=finish,
                                                think_closed=trace.think_closed, workspace=ws, sandbox=sandbox,
                                                call_log=ctx.call_log, mock_state=ctx.mock_api.state)
        except Exception as exc:  # noqa: BLE001 - a broken verifier is a grade error, not a crash
            reward, info = 0.0, {"verifier_error": repr(exc)[:300]}
    finally:
        toolset.close()
        if pool is not None:
            pool.close()
        ws.cleanup()
    turns = [{"text": t.text[-1500:], "finish": t.finish_reason,
              "calls": [{"name": c.name, "args": c.arguments, "error": c.error} for c in t.calls],
              "results_error": [r.is_error for r in t.results]} for t in trace.turns]
    hallucinated = sum(1 for e in ctx.call_log if e.get("error") == "unknown tool")
    n_err = trace.n_tool_errors
    return {"text": trace.turns[-1].text if trace.turns else "", "finish_reason": finish,
            "completion_tokens": iface.completion_tokens, "turns": turns, "reward": float(reward),
            "stop_reason": trace.stop_reason, "tool_calls": trace.n_tool_calls,
            "invalid_calls": trace.n_invalid_calls, "tool_errors": n_err, "hallucinated_tool": hallucinated,
            "recovered": bool(n_err and reward >= 1.0), "think_closed": trace.think_closed,
            "mcp_unsandboxed": mcp_unsandboxed,
            "verifier_info": {k: v for k, v in (info or {}).items() if k != "feedback"} if isinstance(info, dict)
            else {}, "feedback": (info or {}).get("feedback") if isinstance(info, dict) else None}


class ToolEnvTask(Task):
    """Held-out tasks of one tool-environment family (multi-turn episodes)."""
    multi_turn = True
    breakdown = "subfamily"

    def __init__(self, family: str):
        self.family = family
        self.name, self.file = f"tool_{family}", f"tool_heldout_{family}.jsonl"

    def group(self, rec):
        return str(rec.get("subfamily") or rec.get("family") or self.family)

    def build(self, rec, style):  # pragma: no cover - episodes render per turn
        return Request(messages=[{"role": "user", "content": rec["prompt"]}])

    def episode(self, rec, gen, tr, si):
        why = missing_requirements(rec)
        if why:
            return {"text": "", "finish_reason": "skipped", "completion_tokens": 0, "turns": [], "skipped": why}
        return asyncio.run(run_tool_episode(rec, gen, f"{rec['id']}/{si}", max_turns=tr.max_turns,
                                            max_tokens_per_turn=tr.max_tokens))

    def grade_episode(self, rec, sample, tr):
        if sample.get("skipped"):
            return {"correct": False, "grade_error": sample["skipped"], "skipped": True}
        reward = float(sample.get("reward") or 0.0)
        ok = reward >= 1.0
        return {"correct": ok, "reward": reward, "invalid_calls": sample.get("invalid_calls", 0),
                "tool_errors": sample.get("tool_errors", 0), "hallucinated_tool": sample.get("hallucinated_tool", 0),
                "no_recovery": bool(sample.get("tool_errors")) and not ok, "recovered": bool(sample.get("recovered")),
                "stop_reason": sample.get("stop_reason"), "tool_calls": sample.get("tool_calls", 0),
                "no_tool_use": sample.get("tool_calls", 0) == 0}

    def extra_metrics(self, items):
        g = [s for it in items for s in it["grades"] if not s.get("skipped")]
        if not g:
            return {"skipped": sum(1 for it in items for s in it["grades"] if s.get("skipped"))}
        stops = Counter(s.get("stop_reason") for s in g)
        errs = [s for s in g if s.get("tool_errors")]
        return {"skipped": sum(1 for it in items for s in it["grades"] if s.get("skipped")),
                "mean_tool_calls": _mean([s.get("tool_calls", 0) for s in g]),
                "invalid_call_rate": _mean([float(bool(s.get("invalid_calls"))) for s in g]),
                "hallucinated_tool_rate": _mean([float(bool(s.get("hallucinated_tool"))) for s in g]),
                "no_tool_use_rate": _mean([float(s.get("no_tool_use", False)) for s in g]),
                "recovery_rate": _mean([float(s.get("recovered", False)) for s in errs]) if errs else None,
                "stop_reasons": dict(stops)}


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


# ================================================================================================ planning
# A mock project-management API with real logic. Each task = 2-3 sub-goals; the reference plan is known.

PL_FIRST = "Ada Ben Cleo Dario Elif Femi Gita Hana Ivo Jana Karl Lena Milo Nora Omar Pia Ravi Sara Timo Uma".split()
PL_LAST = "Adams Brandt Costa Diaz Eriksen Fontaine Gruber Haas Ito Janssen Kowalski Lund Meier Novak Ortiz".split()
PL_PROJECTS = ["Apollo", "Borealis", "Cascade", "Delta", "Ember", "Fjord", "Granite", "Harbor", "Iris", "Juniper",
               "Kestrel", "Lumen", "Meridian", "Nimbus", "Orchid"]
PL_TITLES = ["Fix login timeout", "Update onboarding docs", "Migrate CI runners", "Rotate API keys",
             "Audit access logs", "Refactor billing module", "Add dark mode", "Benchmark search latency",
             "Clean up feature flags", "Translate release notes", "Review GDPR export", "Patch image upload"]
PL_LABELS = ["security", "docs", "infra", "frontend", "backend", "urgent"]
PL_TOOLS = [
    {"name": "lookup_user", "description": "Find a user by full name. Returns {\"user_id\"}.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "lookup_project", "description": "Find a project by name. Returns {\"project_id\", \"lead_user_id\"}.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "create_ticket", "description": "Create a ticket. Returns {\"ticket_id\"}.",
     "parameters": {"type": "object", "properties": {"project_id": {"type": "string"}, "title": {"type": "string"},
                                                     "priority": {"type": "string", "enum": ["low", "medium", "high"]}},
                    "required": ["project_id", "title", "priority"]}},
    {"name": "assign_ticket", "description": "Assign a ticket to a user.",
     "parameters": {"type": "object", "properties": {"ticket_id": {"type": "string"}, "user_id": {"type": "string"}},
                    "required": ["ticket_id", "user_id"]}},
    {"name": "add_label", "description": "Add a label to a ticket.",
     "parameters": {"type": "object", "properties": {"ticket_id": {"type": "string"}, "label": {"type": "string"}},
                    "required": ["ticket_id", "label"]}},
    {"name": "set_due_date", "description": "Set a ticket's due date (YYYY-MM-DD).",
     "parameters": {"type": "object", "properties": {"ticket_id": {"type": "string"}, "date": {"type": "string"}},
                    "required": ["ticket_id", "date"]}},
    {"name": "send_message", "description": "Send a chat message to a user.",
     "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}, "text": {"type": "string"}},
                    "required": ["user_id", "text"]}},
]
PLAN_INSTRUCTION = (
    "Plan the complete sequence of tool calls that accomplishes the request, but do NOT call any tool now: the "
    "plan is executed later exactly as written, without you seeing the results. Output the plan as a JSON array "
    "inside <plan></plan> tags. Each element is {\"tool\": <name>, \"args\": {...}}. To use a value returned by an "
    "earlier step, write the string \"$<step number>.<field>\" (steps are numbered from 1), e.g. "
    "\"$1.user_id\". Include every needed step and nothing else.")


def _pl_world(rng: random.Random) -> dict:
    people = rng.sample([f"{f} {l}" for f in PL_FIRST for l in PL_LAST], 10)
    users = {n: f"U{rng.randint(100, 999)}{i}" for i, n in enumerate(people)}
    projects = {}
    for i, p in enumerate(rng.sample(PL_PROJECTS, 5)):
        projects[p] = {"project_id": f"P{rng.randint(10, 99)}{i}", "lead_user_id": users[rng.choice(people)]}
    return {"users": users, "projects": projects, "tickets": {}, "messages": [], "next_ticket": rng.randint(200, 800)}


def pl_execute(world: dict, tool: str, args: dict) -> dict:
    """Run one call against the mock world (mutates it); errors are {"error": ...}."""
    w = world
    a = {k: (str(v).strip() if isinstance(v, (str, int, float)) else v) for k, v in (args or {}).items()}
    tick = w["tickets"]
    if tool == "lookup_user":
        uid = next((u for n, u in w["users"].items() if n.casefold() == str(a.get("name", "")).casefold()), None)
        return {"user_id": uid} if uid else {"error": "no such user"}
    if tool == "lookup_project":
        p = next((v for n, v in w["projects"].items() if n.casefold() == str(a.get("name", "")).casefold()), None)
        return dict(p) if p else {"error": "no such project"}
    if tool == "create_ticket":
        if a.get("project_id") not in {p["project_id"] for p in w["projects"].values()}:
            return {"error": "unknown project_id"}
        if a.get("priority") not in ("low", "medium", "high"):
            return {"error": "priority must be low, medium or high"}
        tid = f"T{w['next_ticket']}"
        w["next_ticket"] += 1
        tick[tid] = {"project_id": a["project_id"], "title": a.get("title", ""), "priority": a["priority"],
                     "assignee": None, "labels": [], "due": None}
        return {"ticket_id": tid}
    if tool in ("assign_ticket", "add_label", "set_due_date"):
        t = tick.get(a.get("ticket_id"))
        if t is None:
            return {"error": "unknown ticket_id"}
        if tool == "assign_ticket":
            if a.get("user_id") not in w["users"].values():
                return {"error": "unknown user_id"}
            t["assignee"] = a["user_id"]
        elif tool == "add_label":
            if a.get("label") not in t["labels"]:
                t["labels"].append(a.get("label"))
        else:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(a.get("date", ""))):
                return {"error": "date must be YYYY-MM-DD"}
            t["due"] = a["date"]
        return {"ok": True}
    if tool == "send_message":
        if a.get("user_id") not in w["users"].values():
            return {"error": "unknown user_id"}
        w["messages"].append({"user_id": a["user_id"], "text": str(a.get("text", ""))})
        return {"ok": True}
    return {"error": f"unknown tool {tool}"}


def make_planning_task(seed: int) -> dict:
    """2-3 sub-goals over one world; the reference plan uses symbolic references."""
    rng = random.Random(f"planning/{seed}")
    world = _pl_world(rng)
    people, projects = list(world["users"]), list(world["projects"])
    goals, plan, expect = [], [], {"tickets": [], "messages": []}
    looked_user: dict[str, int] = {}
    looked_proj: dict[str, int] = {}

    def step(tool, args):
        plan.append({"tool": tool, "args": args})
        return len(plan)

    def user_ref(name):
        if name not in looked_user:
            looked_user[name] = step("lookup_user", {"name": name})
        return f"${looked_user[name]}.user_id"

    def proj_ref(name, field="project_id"):
        if name not in looked_proj:
            looked_proj[name] = step("lookup_project", {"name": name})
        return f"${looked_proj[name]}.{field}"

    kinds = rng.sample(["ticket", "ticket_full", "notify_lead", "ticket_notify"], rng.choice([2, 3]))
    for kind in kinds:
        proj, title = rng.choice(projects), rng.choice(PL_TITLES)
        prio = rng.choice(["low", "medium", "high"])
        if kind == "notify_lead":
            text = f"Status update: {title} is on track."
            goals.append(f"send the lead of project {proj} the message \"{text}\"")
            step("send_message", {"user_id": proj_ref(proj, "lead_user_id"), "text": text})
            expect["messages"].append({"lead_of": proj, "text": text})
            continue
        who = rng.choice(people)
        tref_proj = proj_ref(proj)
        tid = step("create_ticket", {"project_id": tref_proj, "title": title, "priority": prio})
        step("assign_ticket", {"ticket_id": f"${tid}.ticket_id", "user_id": user_ref(who)})
        t = {"project": proj, "title": title, "priority": prio, "assignee": who, "labels": [], "due": None}
        desc = f"create a {prio}-priority ticket \"{title}\" in project {proj} and assign it to {who}"
        if kind in ("ticket_full",):
            lab = rng.choice(PL_LABELS)
            due = f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
            step("add_label", {"ticket_id": f"${tid}.ticket_id", "label": lab})
            step("set_due_date", {"ticket_id": f"${tid}.ticket_id", "date": due})
            t.update(labels=[lab], due=due)
            desc += f", label it \"{lab}\" and set its due date to {due}"
        if kind == "ticket_notify":
            text = f"New ticket for you: {title}"
            step("send_message", {"user_id": user_ref(who), "text": text})
            expect["messages"].append({"user": who, "text": text})
            desc += f", then message {who} \"{text}\""
        goals.append(desc)
        expect["tickets"].append(t)
    request = "Please " + "; also ".join(goals) + "."
    tools_txt = "\n".join(json.dumps({"type": "function", "function": t}, ensure_ascii=False) for t in PL_TOOLS)
    prompt = (f"You manage our project tracker through this API:\n{tools_txt}\n\nRequest from your manager: {request}"
              f"\n\n{PLAN_INSTRUCTION}")
    return {"id": f"planning/{seed}", "prompt": prompt, "request": request, "world": world, "reference_plan": plan,
            "expect": expect, "n_goals": len(goals), "subfamily": f"{len(goals)}goals"}


_REF = re.compile(r"^\$(\d+)\.(\w+)$")


def parse_plan(text: str) -> list[dict] | None:
    """The last <plan> JSON array (else the last JSON array / fenced block, else <tool_call> blocks)."""
    m = list(re.finditer(r"<plan>\s*(.*?)\s*(?:</plan>|\Z)", text, re.DOTALL))
    cands = [m[-1].group(1)] if m else []
    cands += [x.group(1) for x in re.finditer(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)][::-1]
    i = text.rfind("[")
    while i >= 0 and len(cands) < 6:
        cands.append(text[i:])
        i = text.rfind("[", 0, i)
    for c in cands:
        c = c.strip().strip("`")
        try:
            obj, _ = json.JSONDecoder().raw_decode(c)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list) and obj and all(isinstance(s, dict) for s in obj):
            return [{"tool": s.get("tool") or s.get("name"), "args": s.get("args") or s.get("arguments") or {}}
                    for s in obj]
    from .parsers import parse_tool_calls

    calls, _, _ = parse_tool_calls(text)
    return [{"tool": c.name, "args": c.arguments} for c in calls] or None


def execute_plan(rec: dict, plan: list[dict]) -> dict:
    """Run the plan in a copy of the task's world; resolve "$k.field" references; check the final state."""
    world = copy.deepcopy(rec["world"])
    outs: list[dict] = []
    order_errors, call_errors, resolved = 0, 0, []
    for i, s in enumerate(plan, 1):
        args, bad = {}, False
        for k, v in (s.get("args") or {}).items():
            m = _REF.match(v) if isinstance(v, str) else None
            if m:
                j, field = int(m.group(1)), m.group(2)
                if j >= i or j < 1 or field not in outs[j - 1]:
                    bad = True
                    v = None
                else:
                    v = outs[j - 1][field]
            args[k] = v
        if bad:
            order_errors += 1
        out = pl_execute(world, str(s.get("tool")), args)
        call_errors += int("error" in out)
        outs.append(out)
        resolved.append((s.get("tool"), json.dumps(args, sort_keys=True, default=str)))
    # reference plan, resolved in a fresh world (ids are deterministic per world)
    rw = copy.deepcopy(rec["world"])
    routs, ref_resolved = [], []
    for s in rec["reference_plan"]:
        args = {k: (routs[int(_REF.match(v).group(1)) - 1][_REF.match(v).group(2)]
                    if isinstance(v, str) and _REF.match(v) else v) for k, v in s["args"].items()}
        routs.append(pl_execute(rw, s["tool"], args))
        ref_resolved.append((s["tool"], json.dumps(args, sort_keys=True, default=str)))
    want, have = Counter(ref_resolved), Counter(resolved)
    missing = sum((want - have).values())
    extra = sum((have - want).values())
    failed = _check_state(rec, world)
    return {"ok": not failed and not call_errors, "failed": failed, "missing_steps": missing, "extra_steps": extra,
            "order_errors": order_errors, "call_errors": call_errors, "plan_len": len(plan),
            "ref_len": len(rec["reference_plan"])}


def _check_state(rec: dict, world: dict) -> list[str]:
    users = world["users"]
    failed = []
    tickets = list(world["tickets"].values())
    want = rec["expect"]["tickets"]
    if len(tickets) != len(want):
        failed.append(f"{len(tickets)} tickets created, {len(want)} expected")
    pid = {n: p["project_id"] for n, p in world["projects"].items()}
    for t in want:
        hit = [x for x in tickets if x["project_id"] == pid[t["project"]] and
               " ".join(x["title"].split()).casefold() == t["title"].casefold()]
        if not hit:
            failed.append(f"no ticket {t['title']!r} in {t['project']}")
            continue
        x = hit[0]
        if x["priority"] != t["priority"]:
            failed.append(f"{t['title']!r}: priority {x['priority']}")
        if x["assignee"] != users[t["assignee"]]:
            failed.append(f"{t['title']!r}: not assigned to {t['assignee']}")
        if sorted(x["labels"]) != sorted(t["labels"]):
            failed.append(f"{t['title']!r}: labels {x['labels']}")
        if x["due"] != t["due"]:
            failed.append(f"{t['title']!r}: due {x['due']}")
    msgs = list(world["messages"])
    wm = rec["expect"]["messages"]
    if len(msgs) != len(wm):
        failed.append(f"{len(msgs)} messages sent, {len(wm)} expected")
    for m in wm:
        uid = world["projects"][m["lead_of"]]["lead_user_id"] if "lead_of" in m else users[m["user"]]
        if not any(x["user_id"] == uid and m["text"].casefold() in x["text"].casefold() for x in msgs):
            failed.append(f"message {m['text']!r} not sent to the right user")
    return failed


class PlanningTask(Task):
    """Plan-then-execute (single generation; the plan is executed in the mock world)."""
    name, file, breakdown = "planning", "planning.jsonl", "subfamily"

    def build(self, rec, style):
        return Request(messages=[{"role": "user", "content": rec["prompt"]}])

    def grade(self, rec, parsed, style):
        if not parsed.scorable:
            return {"correct": False, "plan_parsed": False}
        plan = parse_plan(parsed.answer)
        if not plan:
            return {"correct": False, "plan_parsed": False}
        r = execute_plan(rec, plan)
        return {"correct": r["ok"], "plan_parsed": True, **r}

    def extra_metrics(self, items):
        g = [s for it in items for s in it["grades"]]
        p = [s for s in g if s.get("plan_parsed")]
        return {"plan_parsed_rate": _mean([float(bool(s.get("plan_parsed"))) for s in g]),
                "missing_step_rate": _mean([float(s["missing_steps"] > 0) for s in p]),
                "extra_step_rate": _mean([float(s["extra_steps"] > 0) for s in p]),
                "order_error_rate": _mean([float(s["order_errors"] > 0) for s in p]),
                "call_error_rate": _mean([float(s["call_errors"] > 0) for s in p])}


def build_planning(out: Path, n: int = 80, seed: int = 20261216) -> list[dict]:
    recs = [make_planning_task(seed * 1000 + i) for i in range(n)]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "planning.jsonl").open("w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[capeval-data] planning.jsonl: {len(recs)} records", flush=True)
    return recs


def _build_toolenv(out, args):
    import sys

    here = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(here))
    import build_heldout_envs as B  # noqa: E402

    src = getattr(args, "heldout_src", None) or os.environ.get("CAPEVAL_HELDOUT_SRC")
    store = getattr(args, "web_store", None) or os.environ.get("CAPEVAL_HELDOUT_WEB_STORE")
    sigs = os.environ.get("CAPEVAL_HELDOUT_SIGS")
    B.build(Path(out), Path(src) if src else None, store, Path(sigs) if sigs else None)


# ================================================================================================ pi harness
# Held-out repo bug-fix tasks driven through the pi coding agent (oellm_autoexp/traces/pi_harness.py: pi runs
# inside the sandbox and talks to a local TeacherProxy). The proxy's client here is the capeval gen: pi's OpenAI
# chat requests are rendered with the run's template, generated as token ids, and parsed harness-side (reasoning,
# <tool_call> JSON or XML) back into an OpenAI message with tool_calls. Reward = the task's hidden tests.

PI_ENV_DEFAULT = "/gpfs/projects/ehpc533/users/korbip/hybrid_v019/pi_node"


def _pi_paths() -> tuple[str | None, str | None]:
    from oellm_autoexp.traces.pi_harness import detect_node

    node, root = detect_node()
    if not node and os.path.exists(f"{PI_ENV_DEFAULT}/bin/node"):
        node = f"{PI_ENV_DEFAULT}/bin/node"
        cand = f"{PI_ENV_DEFAULT}/lib/node_modules/@earendil-works/pi-coding-agent"
        root = root or (cand if os.path.isdir(cand) else None)
    return node, root


def _oa_message(m: dict) -> dict:
    """An OpenAI chat message from pi -> the dict our renderer passes to the chat template."""
    out = {"role": m.get("role", "user"), "content": m.get("content")}
    c = out["content"]
    if isinstance(c, list):
        out["content"] = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    if out["content"] is None:
        out["content"] = ""
    if out["role"] == "developer":
        out["role"] = "system"
    if m.get("tool_calls"):
        out["tool_calls"] = m["tool_calls"]
    for k in ("reasoning_content", "reasoning"):
        if m.get(k):
            out["reasoning_content"] = m[k]
            break
    return out


class GenChatClient:
    """``client.post("/chat/completions", req)`` for TeacherProxy, backed by the capeval gen."""
    model = "teacher"

    def __init__(self, gen, key: str, thinking: bool):
        self.gen, self.key, self.thinking = gen, key, thinking
        self.n = 0
        self.completion_tokens = 0
        self.malformed = 0

    async def post(self, path: str, req: dict):
        from .parsers import parse_tool_calls, split_reasoning

        msgs = [_oa_message(m) for m in req.get("messages") or []]
        n = self.n
        self.n += 1
        out = await asyncio.to_thread(self.gen, msgs, req.get("tools") or None, key=f"{self.key}/{n}",
                                      max_tokens=req.get("max_tokens") or req.get("max_completion_tokens"))
        self.completion_tokens += int(out.get("completion_tokens") or 0)
        fin = out.get("finish_reason") or "stop"
        p = split_reasoning(out["text"], fin, thinking=self.thinking)
        calls, bad, content = parse_tool_calls(p.answer)
        self.malformed += bad
        msg: dict = {"role": "assistant", "content": content}
        if p.reasoning:
            msg["reasoning_content"] = p.reasoning
        if calls:
            msg["tool_calls"] = [{"id": f"call_{n}_{k}", "type": "function",
                                  "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
                                 for k, c in enumerate(calls)]
        finish = "length" if fin in ("length", "context") else ("tool_calls" if calls else "stop")
        resp = {"id": f"chatcmpl-capeval-{n}", "object": "chat.completion", "created": 0, "model": self.model,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": out.get("prompt_tokens", 0),
                          "completion_tokens": out.get("completion_tokens", 0)}}
        return resp, "capeval", 0.0


async def run_pi_episode(rec: dict, gen, key: str, thinking: bool, invoke_timeout_s: float = 1800.0) -> dict:
    from oellm_autoexp.traces import pi_harness as ph
    from oellm_autoexp.traces.generate import TeacherConfig

    node, root = _pi_paths()
    client = GenChatClient(gen, key, thinking)
    proxy = ph.TeacherProxy(client)
    url = await proxy.start()
    sb = {"workspace_root": os.environ.get("CAPEVAL_WORKSPACE_ROOT") or os.environ.get("TMPDIR") or None}
    if os.environ.get("CAPEVAL_PI_SANDBOX_REQUIRE") is not None:
        sb["require"] = [x for x in os.environ["CAPEVAL_PI_SANDBOX_REQUIRE"].split(",") if x]
    cfg = ph.PiConfig.from_dict({"node": node, "pi_root": root, "base_url": url, "model": "teacher",
                                 "rephrase": False, "invoke_timeout_s": invoke_timeout_s, "retries": 2,
                                 "sandbox": {k: v for k, v in sb.items() if v is not None}})
    sandbox = ph.make_sandbox(cfg)
    session = {"id": rec["id"], "family": "pi_coding", "workspace": rec.get("workspace") or {},
               "segments": [{"prompt": rec["prompt"], "verifier": rec["verifier"]}]}
    try:
        r = await ph.run_pi_session(session, TeacherConfig(name="eval", model="teacher", base_urls=[url]), cfg,
                                    sandbox, user=None, workspace_root=sb.get("workspace_root"))
    finally:
        await proxy.close()
    segs = (r.get("verify") or {}).get("segments") or []
    reward = float(segs[-1]["reward"]) if segs and segs[-1].get("reward") is not None else 0.0
    st = r.get("stats") or {}
    conv = r.get("conversation") or []
    last = next((m["content"] for m in reversed(conv) if m.get("role") == "assistant"), "")
    return {"text": last if isinstance(last, str) else json.dumps(last)[-2000:],
            "finish_reason": "stop" if segs and segs[-1].get("rc") == 0 else "error",
            "completion_tokens": client.completion_tokens, "turns": [{k: v for k, v in sg.items() if k != "stderr"}
                                                                     for sg in segs],
            "reward": reward, "stop_reason": ",".join(r.get("drop_reasons") or []) or "answer",
            "tool_calls": sum(sg.get("tool_calls") or 0 for sg in segs), "invalid_calls": client.malformed,
            "tool_errors": int(st.get("tool_errors") or 0), "hallucinated_tool": 0,
            "recovered": bool(st.get("tool_errors") and reward >= 1.0), "pi_error": r.get("error"),
            "requests": client.n}


class PiCodingTask(ToolEnvTask):
    """Held-out repo bug-fix tasks (tool_heldout_repo.jsonl) solved through the pi coding agent."""

    def __init__(self):
        super().__init__("repo")
        self.name, self.file = "pi_coding", "tool_heldout_repo.jsonl"

    def episode(self, rec, gen, tr, si):
        node, root = _pi_paths()
        if not node or not root:
            return {"text": "", "finish_reason": "skipped", "completion_tokens": 0, "turns": [],
                    "skipped": "requires node + the pi package ($OELLM_PI_NODE / $OELLM_PI_ROOT)"}
        return asyncio.run(run_pi_episode(rec, gen, f"{rec['id']}/{si}", thinking=tr.thinking is not False))


TASKS_EXT = [ToolEnvTask(f) for f in FAMILIES] + [PlanningTask(), PiCodingTask()]
DATA_BUILDERS = {"planning": lambda out, args: build_planning(Path(out)), "toolenv": _build_toolenv}


def _self_register() -> None:
    """tasks_cap.register imports this module; if this module was imported first (tasks.py then sees it half
    initialised, without TASKS_EXT), register here instead."""
    from .tasks import TASKS

    for t in TASKS_EXT:
        TASKS.setdefault(t.name, t)


_self_register()
