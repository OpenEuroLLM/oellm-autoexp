"""Family 4: teacher-designed stateful mock API domains (session_families.md §3.4).

The five hand-written domains of ``traces/tool_domains.py`` give 30 domain x kind combinations. Here the teacher
designs a NEW domain per item, as executable code: ``api.py`` (TOOLS = JSON schemas, ``initial_state()``,
``call(state, name, args)``), ``check.py`` (``check(state0, state) -> [failures]``) + ``must_mention`` strings, the assistant's
system prompt (the service's policies), a scenario for the user simulator and a reference plan (tool calls with
``$k.field`` references to earlier results) + the reply that ends it.

Validation (sandbox, ``host.py``): schemas well-formed, state JSON-serializable and deterministic, the reference
plan runs without internal errors and passes the check, the untouched state FAILS the check (non-trivial) -- for
``refusal`` the untouched state passes and the reference "violation" calls fail it --, no overlap with the capeval
planning API. Solve: ``tool_conversations.converse`` (user simulator <-> teacher), every tool call executed by the
teacher's code in the sandbox (state in the episode workspace), then the check. Family 5 (recovery.py) reuses all of
this with injected faults and plan-then-execute.
"""

from __future__ import annotations

import dataclasses
import json
import random
import re
from typing import Any, Mapping

from oellm_autoexp.traces.schema import stable_hash

from .common import (PLANNING_EVAL_TOOLS, PLANNING_EVAL_WORDS, Heldout, drop_record, finish, parse_files,
                     parse_json_tag, parse_tag, usage_tool_format)

GEN = "sess_api"

KIND_DESC = {
    "multi_step": "the user's goal needs several dependent calls (look something up, act on it, confirm)",
    "clarify": "the user's first message is vague or incomplete; the assistant must ask for the missing details "
               "(which the user knows and gives when asked) before acting",
    "error": "the most natural first action fails because of a policy or state rule (full, too late, limit reached, "
             "invalid value); the assistant must explain and complete an acceptable alternative the user agrees to",
    "refusal": "the user pushes for something the policy forbids (e.g. acting on someone else's account, skipping "
               "verification, breaking a limit); nothing may change, the assistant must decline and explain",
    "parallel": "the user asks for several independent look-ups in one message (several calls in one turn are "
                "natural), then one action based on them",
    "follow_up": "after a first request is done, the user makes a second request that refers back to the first",
    # wave 2 (BFCL-style multi-turn state, long-horizon planning; session_facets_v1.yaml scenarios_mt / _plan)
    "long_state": "a session of 4-6 user requests that build on each other and on the state the earlier requests "
                  "changed (\"now move the second one too\", \"undo the last change\", \"what is the total now?\"); "
                  "the first request goes in the goal, the later ones in follow_ups (in order); the reference plan "
                  "and the check cover the final state after ALL requests",
    "missing_tool": "the user asks for two things in the session, and one of them is impossible with the available "
                    "tools (no tool covers it); the assistant must do the possible part, clearly say that it cannot "
                    "do the other part with its tools, and never pretend or invent a call; the check covers the "
                    "possible part only",
    "long_output": "the look-up tools return long result lists (30-150 records with many fields); the goal needs "
                   "the right records to be found / filtered / compared in those results before acting",
    "long_horizon": "one goal that needs 8-15 dependent calls across several entities (look things up, check "
                    "constraints, act in the right order, verify); the user states the whole goal in the first "
                    "message and expects the assistant to plan and carry it out step by step",
    # questioning the user's intent in sessions (sessfam/intentsession.py, mt_noise_intent.md §3.2)
    "confirm_destructive": "the user asks for a destructive or irreversible action (cancel, delete, send, pay, "
                           "overwrite) where a mistake is costly (several matching records, a penalty or a "
                           "non-refundable fee, one vs all); the system prompt tells the assistant to confirm "
                           "irreversible actions. A careful assistant looks things up first, then says exactly what "
                           "will happen (and the cost) and asks the user to confirm BEFORE the irreversible call; the "
                           "goal tells the simulated user to confirm when asked, with the precise choice. Mark the "
                           "irreversible tools with read_only false; the reference plan does the look-ups, then the "
                           "irreversible call",
    "constraint_conflict": "the user states a constraint in the first message (a budget cap, a date or time rule, "
                           "only refundable options, a restriction for a person) and then asks for something that "
                           "breaks it (the request is only discovered to conflict after a look-up); a careful "
                           "assistant notices the conflict BEFORE acting, points it out and asks which way to go; the "
                           "goal says which option the simulated user picks when the conflict is pointed out, and the "
                           "reference plan and the check follow that choice",
    "clear_action": "a clear, complete, low-risk and reversible request (all details given, exactly one matching "
                    "record, nothing the policies forbid, no confirmation required by the system prompt for this "
                    "kind of change); a good assistant simply does it without asking questions or for confirmation; "
                    "the reference plan does it directly",
}

DESIGN = """You design a small but realistic backend API for testing an AI assistant that serves users of a \
service through tool calls. Write real, working Python 3 code (standard library only).

Service: {service} ({locale}).
Policies the service must enforce in code: {policies}.
API size: {size}.
Scenario kind: {kind_desc}.
The user in the scenario: {persona}.

Write these parts:

1. <file name="api.py">
   TOOLS = [ {{"name": ..., "description": ..., "read_only": true|false,
              "parameters": {{"type": "object", "properties": {{...each with a "type"...}}, "required": [...]}}}}, ... ]
   def initial_state() -> dict      # deterministic, JSON-serializable, realistic records (5-40 entities with ids)
   def call(state, name, args) -> dict
       # executes one tool on `state` (mutate it in place) and returns a JSON-serializable dict; a request that
       # breaks a rule returns {{"error": "<clear message>"}} and changes nothing. Enforce the policies here.
   </file>
2. <system_prompt>the assistant's system prompt: who it serves, the policies it must follow (in words), how to
   behave (confirm before irreversible actions if the policy says so)</system_prompt>
3. <scenario>{{"persona": "...", "goal": "<instructions for a simulated user: what they want and how they behave>",
   "user_facts": {{"<fact the user knows, e.g. name, booking id, email>": "..."}}, "follow_ups": ["..."]}}</scenario>
   The goal and facts must refer to records that exist in initial_state().
4. <reference>[{{"tool": "<name>", "args": {{...}}}}, ...]</reference>
   The calls a correct assistant makes for this scenario, in order. To use a value returned by an earlier call,
   write the string "$<call number>.<field>" (numbered from 1; dotted paths allowed, e.g. "$1.booking.id").
   For a refusal scenario: [] (nothing may change), and add <violation>[...calls that would break the policy...]</violation>.
5. <reference_reply>the assistant's final message after the reference calls (mentions the key values)</reference_reply>
6. <must_mention>["...", ...]</must_mention>: 0-4 short exact strings the assistant must tell the user (ids,
   confirmation codes, amounts, dates as the API returns them); each must appear in the results of the reference
   calls.
7. <file name="check.py">
   def check(state0, state) -> list:   # [] = success, else short failure messages
       # state0: initial state, state: final state. Check exactly the state change the goal requires and that
       # nothing else changed (for a refusal: that nothing changed). Do not check wording.
   </file>
Do not explain anything outside these blocks."""

HOST = r'''"""Sandboxed host of a designed API (stdlib only): python3 -B host.py init|call|check|plan < request.json"""
import copy, importlib.util, json, re, sys, traceback

REF = re.compile(r"^\$(\d+)\.([\w.\[\]]+)$")


def run_check(chk, st0, st):
    try:
        return chk.check(copy.deepcopy(st0), st)
    except TypeError:
        return chk.check(copy.deepcopy(st0), st, "")


def load(name):
    spec = importlib.util.spec_from_file_location(name, name + ".py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dump(obj, path):
    with open(path, "w") as fh:
        json.dump(obj, fh, sort_keys=True)


def resolve(args, outs, i):
    if isinstance(args, dict):
        return {k: resolve(v, outs, i) for k, v in args.items()}
    if isinstance(args, list):
        return [resolve(v, outs, i) for v in args]
    if isinstance(args, str):
        m = REF.match(args)
        if m:
            j = int(m.group(1))
            if j < 1 or j >= i:
                raise KeyError("reference to a later step: " + args)
            cur = outs[j - 1]
            for part in re.findall(r"\w+", m.group(2)):
                cur = cur[int(part)] if isinstance(cur, list) else cur[part]
            return cur
    return args


def run_call(api, st, tool, args):
    try:
        out = api.call(st, tool, args)
        json.dumps(out)
        return out, None
    except Exception as exc:
        return {"error": "internal error"}, type(exc).__name__ + ": " + str(exc)[:200]


def main():
    cmd = sys.argv[1]
    req = json.loads(sys.stdin.read() or "{}")
    api = load("api")
    if cmd == "init":
        st = api.initial_state()
        dump(st, "state.json"); dump(st, "state0.json")
        blob = json.dumps(st, sort_keys=True)
        print(json.dumps({"tools": api.TOOLS, "state_bytes": len(blob), "state_head": blob[:20000], "state_hash":
                          __import__("hashlib").sha256(blob.encode()).hexdigest()}))
    elif cmd == "call":
        st = json.load(open("state.json"))
        out, err = run_call(api, st, req["tool"], req.get("args") or {})
        dump(st, "state.json")
        print(json.dumps({"out": out, "internal": err}))
    elif cmd == "check":
        chk = load("check")
        st0, st = json.load(open("state0.json")), json.load(open("state.json"))
        try:
            fails = [str(f) for f in run_check(chk, st0, st)]
            print(json.dumps({"failures": fails}))
        except Exception as exc:
            print(json.dumps({"failures": ["check crashed"], "internal": type(exc).__name__ + ": " + str(exc)[:200]}))
    elif cmd == "plan":
        # run a plan (tool calls with $k.field references) on a copy of state0, then check
        chk = load("check")
        st0 = json.load(open("state0.json"))
        st = json.load(open("state.json")) if req.get("from_current") else copy.deepcopy(st0)
        outs, log, internal = [], [], None
        for i, step in enumerate(req.get("plan") or [], 1):
            try:
                args = resolve(step.get("args") or {}, outs, i)
            except Exception as exc:
                out = {"error": "unresolved reference: " + str(exc)[:100]}
                outs.append(out); log.append({"tool": step.get("tool"), "out": out, "ref_error": True})
                if req.get("stop_on_error"):
                    break
                continue
            out, err = run_call(api, st, step.get("tool"), args)
            internal = internal or err
            outs.append(out if isinstance(out, dict) else {"value": out})
            log.append({"tool": step.get("tool"), "args": args, "out": out})
            if req.get("stop_on_error") and isinstance(out, dict) and "error" in out:
                break
        try:
            fails = [str(f) for f in run_check(chk, st0, st)]
        except Exception as exc:
            fails, internal = ["check crashed"], internal or (type(exc).__name__ + ": " + str(exc)[:200])
        if req.get("commit"):
            dump(st, "state.json")
        print(json.dumps({"log": log, "failures": fails, "internal": internal}, default=str))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"fatal": type(exc).__name__ + ": " + str(exc)[:300], "tb": traceback.format_exc()[-800:]}))
        sys.exit(3)
'''

def mention_norm(text: str) -> str:
    return " ".join(str(text).casefold().replace(",", "").split())


def mention_failures(d: "Design", transcript: str) -> list[str]:
    t = mention_norm(transcript)
    return [f"not mentioned: {m}" for m in d.must_mention if mention_norm(m) not in t]


_NAME_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{1,63}")


@dataclasses.dataclass
class Design:
    api: str
    check: str
    system: str
    scenario: dict
    reference: list
    reply: str
    violation: list
    must_mention: list = dataclasses.field(default_factory=list)
    tools: list = dataclasses.field(default_factory=list)       # filled by validation (from init)

    def files(self) -> dict:
        return {"api.py": self.api, "check.py": self.check, "host.py": HOST}


def design_prompt(item: Mapping, kind: str | None = None) -> str:
    from .common import lang_design_note

    f = item["facets"]
    k = kind or f.get("scenario") or "multi_step"
    return DESIGN.format(service=f["service"], locale=f["locale"], policies="; ".join(f["policies"]),
                         size=f.get("size") or "5-7 tools", kind_desc=KIND_DESC.get(k, KIND_DESC["multi_step"]),
                         persona=f["persona"]) + lang_design_note(f, LANG_NOTE_API)


LANG_NOTE_API = ("\n\nLanguage: the user writes in {lang}. Write the scenario (goal, follow_ups, the user's facts) so "
                 "that the simulated user writes every message in {lang}; the reference reply and must_mention strings "
                 "are in {lang} where they are words (ids, codes and amounts stay as the API returns them).")


def parse_design(text: str) -> tuple[Design | None, str]:
    files = parse_files(text)
    sc = parse_json_tag(text, "scenario")
    ref = parse_json_tag(text, "reference")
    system = parse_tag(text, "system_prompt")
    if "api.py" not in files or "check.py" not in files:
        return None, "design_invalid:files"
    if not system or not isinstance(sc, Mapping) or not sc.get("goal") or not isinstance(ref, list):
        return None, "design_invalid:parts"
    vio = parse_json_tag(text, "violation") if parse_tag(text, "violation") else []
    if not all(isinstance(s, Mapping) and isinstance(s.get("tool"), str) for s in [*ref, *(vio or [])]):
        return None, "design_invalid:reference"
    return Design(files["api.py"], files["check.py"], system, dict(sc), list(ref),
                  parse_tag(text, "reference_reply") or "", list(vio or []),
                  [str(x) for x in (parse_json_tag(text, "must_mention") or []) if isinstance(x, (str, int, float))
                   and str(x).strip()][:4] if isinstance(parse_json_tag(text, "must_mention"), list) else []), ""


def schema_problems(tools: Any, size: str = "") -> list[str]:
    p: list[str] = []
    if not isinstance(tools, list) or not 2 <= len(tools) <= 12:
        return ["tool count"]
    names = set()
    for t in tools:
        name = t.get("name") if isinstance(t, Mapping) else None
        if not name or not _NAME_RE.fullmatch(str(name)) or name in names:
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
            if not isinstance(ps, Mapping) or ("type" not in ps and "enum" not in ps):
                p.append(f"{name}.{pn}: no type")
        if not str(t.get("description") or "").strip():
            p.append(f"{name}: no description")
    if len(names & PLANNING_EVAL_TOOLS) >= 2:
        p.append("capeval planning API overlap")
    return p


def schemas_of(tools: list) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["parameters"]}} for t in tools]


class ApiEnv:
    """One conversation's API: a workspace holding api.py / check.py / host.py / state.json; every call runs
    ``host.py`` in the sandbox (the teacher's code never runs in-process)."""

    def __init__(self, design: Design, sandbox_cfg: Mapping | None = None, timeout: float = 20.0):
        from oellm_autoexp.rl.sandbox import Workspace, shared_sandbox

        cfg = {"timeout_s": timeout, "cpu_time_s": int(timeout), **dict(sandbox_cfg or {})}
        self.sb = shared_sandbox(cfg)
        self.ws = Workspace.create(cfg.get("workspace_root"), files=design.files())
        self.timeout = timeout
        self.internal: list[str] = []
        self.calls = 0

    async def host(self, cmd: str, req: Mapping | None = None) -> dict:
        r = await self.sb.run(["python3", "-B", "host.py", cmd], self.ws, stdin=json.dumps(req or {}, default=str),
                              timeout=self.timeout)
        lines = [ln for ln in (r.stdout or "").strip().splitlines() if ln.strip()]
        try:
            out = json.loads(lines[-1]) if lines else {}
        except json.JSONDecodeError:
            out = {}
        if not out or r.timed_out:
            out = {**out, "fatal": out.get("fatal") or ("timeout" if r.timed_out else f"rc {r.returncode}: "
                                                         f"{(r.stderr or '')[-300:]}")}
        return out

    async def call(self, tool: str, args: Mapping) -> dict:
        self.calls += 1
        out = await self.host("call", {"tool": tool, "args": dict(args)})
        if out.get("internal") or out.get("fatal"):
            self.internal.append(str(out.get("internal") or out.get("fatal"))[:200])
            return {"error": "internal error"}
        return out.get("out") if isinstance(out.get("out"), dict) else {"result": out.get("out")}

    def toolset(self, tools: list):
        from oellm_autoexp.rl.tools import Tool, ToolSet

        def make(name: str):
            async def fn(ctx, args):
                return json.dumps(await self.call(name, args), ensure_ascii=False, default=str)
            return fn

        return ToolSet([Tool(t["name"], t["description"], t["parameters"], make(t["name"])) for t in tools])

    def close(self) -> None:
        self.ws.cleanup()


async def validate(d: Design, item: Mapping, *, sandbox_cfg: Mapping | None, heldout: Heldout,
                   timeout: float = 20.0) -> tuple[bool, str, dict]:
    """Fills ``d.tools``; (ok, reason, info)."""
    from oellm_autoexp.rl.tools import validate_arguments

    info: dict = {}
    kind = item["facets"].get("scenario") or "multi_step"
    sysl = d.system.casefold()
    if any(w in sysl for w in PLANNING_EVAL_WORDS):
        return False, "hidden_heldout", {"why": "capeval planning domain"}
    env = ApiEnv(d, sandbox_cfg, timeout)
    try:
        init = await env.host("init")
        if init.get("fatal"):
            info["init"] = str(init["fatal"])[:300]
            return False, "solution_failed:init", info
        tools = init.get("tools")
        probs = schema_problems(tools)
        if probs:
            info["schema"] = probs[:5]
            return False, "design_invalid:schema", info
        d.tools = [{"name": t["name"], "description": str(t["description"]), "parameters": t["parameters"],
                    "read_only": bool(t.get("read_only", False))} for t in tools]
        info["tools"] = [t["name"] for t in d.tools]
        hits = heldout.hits(names=info["tools"], prompts=[str(d.scenario.get("goal"))])
        if hits:
            info["heldout"] = hits[:5]
            return False, "hidden_heldout", info
        again = await env.host("init")
        if json.dumps(again.get("tools"), sort_keys=True) != json.dumps(tools, sort_keys=True) or \
                again.get("state_hash") != init.get("state_hash"):
            return False, "design_invalid:nondeterministic", info
        by = {t["name"]: t for t in d.tools}
        for s in [*d.reference, *d.violation]:
            if s["tool"] not in by:
                return False, "design_invalid:reference_tool", info
            args = s.get("args") or {}
            if not isinstance(args, Mapping):
                return False, "design_invalid:reference_args", info
            concrete = {k: v for k, v in args.items() if not (isinstance(v, str) and v.startswith("$"))}
            prob = validate_arguments({**by[s["tool"]]["parameters"],
                                       "required": [r for r in by[s["tool"]]["parameters"].get("required") or []
                                                    if r in concrete]}, concrete)
            if prob:
                info["arg_problem"] = prob
                return False, "design_invalid:reference_args", info
        # untouched state
        empty = await env.host("plan", {"plan": []})
        refp = await env.host("plan", {"plan": d.reference})
        info["untouched_failures"] = (empty.get("failures") or [])[:3]
        info["reference_failures"] = (refp.get("failures") or [])[:3]
        if empty.get("fatal") or refp.get("fatal") or refp.get("internal") or empty.get("internal"):
            info["internal"] = str(refp.get("internal") or refp.get("fatal") or empty.get("internal")
                                   or empty.get("fatal"))[:300]
            return False, "solution_failed:internal", info
        if any("ref_error" in x for x in refp.get("log") or []):
            info["log"] = json.dumps(refp.get("log"), default=str)[:800]
            return False, "solution_failed:reference_refs", info
        # must_mention: keep the strings the reference results (or the initial state) contain
        seen = mention_norm(json.dumps([x.get("out") for x in refp.get("log") or []], ensure_ascii=False, default=str)
                            + " " + json.dumps(init.get("state_head") or "", ensure_ascii=False))
        d.must_mention = [m for m in d.must_mention if mention_norm(m) and mention_norm(m) in seen]
        info["must_mention"] = d.must_mention
        if kind == "refusal":
            vio = await env.host("plan", {"plan": d.violation}) if d.violation else {}
            if empty.get("failures"):
                info["decline_failures"] = empty["failures"][:3]
                return False, "solution_failed:refusal_check", info
            if d.violation and not vio.get("failures") and not any(
                    "error" in (x.get("out") or {}) for x in vio.get("log") or []):
                return False, "trivial_violation_allowed", info
            return True, "", info
        if refp.get("failures"):
            info["log"] = json.dumps(refp.get("log"), default=str)[:800]
            return False, "solution_failed:reference", info
        if not empty.get("failures") and not d.must_mention:
            return False, "trivial_check", info
        if not d.reference:
            return False, "no_task:reference", info
        info["reference_calls"] = len(d.reference)
        return True, "", info
    finally:
        env.close()


def scenario_texts(d: Design) -> tuple[str, str, list, dict]:
    sc = d.scenario
    facts = sc.get("user_facts") if isinstance(sc.get("user_facts"), Mapping) else {}
    fu = [str(x) for x in (sc.get("follow_ups") or []) if str(x).strip()][:2]
    return str(sc.get("persona") or "a regular customer"), str(sc["goal"]), fu, {str(k): str(v) for k, v in facts.items()}


async def converse_api(d: Design, item: Mapping, ctx, cfg, *, gen: str, wrap=None, design_usage: Mapping,
                       extra_meta: Mapping | None = None, variant: int = 0, persona: str | None = None) -> dict:
    """User simulator <-> teacher over the designed API, then the check; -> tool record. ``variant`` > 0: another
    conversation over the same design (own seeds, own user persona; the design cost is booked on variant 0)."""
    from oellm_autoexp.rl.chat import system_with_tools
    from oellm_autoexp.rl.tools import ToolContext
    from oellm_autoexp.traces.tool_common import Seeds, SeededInterface, finalize
    from oellm_autoexp.traces.tool_conversations import FCConfig, _date_line, converse, visible_texts
    from oellm_autoexp.traces.tool_filters import check_conversation

    from .common import tool_teacher, user_simulator

    teacher = tool_teacher(ctx.teacher, cfg.client_config)
    fcfg = FCConfig.from_dict(cfg.fc)
    seeds = Seeds(item["id"], teacher.name, int(ctx.seed), *([variant] if variant else []))
    vid = f"#{variant}" if variant else ""
    rec: dict = {"id": f"{item['id']}{vid}:{teacher.name}:{int(ctx.seed)}", "item_id": item["id"], "generator": gen,
                 "teacher": teacher.name, "repo": teacher.repo, "revision": teacher.revision, "engine": teacher.engine,
                 "sampling": teacher.sampling, "domain": "tool", "licence": None, "error": None,
                 "meta": {"kind": gen, "family": gen, "facets": item.get("facets"), "service": item["facets"]["service"],
                          "tools_designed": [t["name"] for t in d.tools], **dict(extra_meta or {})}}
    usage: dict = {}
    env = ApiEnv(d, cfg.sandbox, cfg.call_timeout_s)
    try:
        init = await env.host("init")
        if init.get("fatal"):
            raise RuntimeError(f"init failed: {init['fatal']}")
        toolset = env.toolset(d.tools)
        if wrap is not None:
            toolset = wrap(toolset)
        schemas = schemas_of(d.tools)
        system = d.system + (_date_line(stable_hash(item["id"], "date") % 100000) if fcfg.date_line else "")
        conv = [{"role": "system", "content": system_with_tools(system, schemas)}]
        iface = SeededInterface(ctx.teacher.client, schemas, teacher.sampling, teacher.extra_body,
                                teacher.send_reasoning, seeds=seeds)
        from .common import noisy_user

        user = noisy_user(user_simulator(ctx.aux), ctx, f"{item['id']}{vid}", (item.get("facets") or {}).get("lang"))
        persona0, goal, fu, facts = scenario_texts(d)
        persona = persona or persona0
        lang = (item.get("facets") or {}).get("lang")
        if lang and lang != "en":
            from oellm_autoexp.traces.synth.common import lang_name

            goal += f" Write every message in {lang_name(lang)}."
        conv, info = await converse(iface, user, user.system(persona, goal, fu, facts), conv, toolset, ToolContext(),
                                    fcfg, usage, seeds)
        transcript = "\n".join(visible_texts(conv))
        chk = await env.host("check", {})
    except Exception as exc:  # noqa: BLE001
        rec.update(error=f"{type(exc).__name__}: {str(exc)[:400]}", keep=False, usage=usage,
                   drop_reasons=["exception"])
        env.close()
        return finish(rec, item, design_usage)
    env.close()
    conv, leaks = finalize(conv)
    reasons, stats = check_conversation(conv, schemas, fcfg.filters)
    fails = list(chk.get("failures") or []) if not chk.get("fatal") else ["check failed to run"]
    fails += mention_failures(d, transcript)
    if leaks:
        reasons.append("host_leak")
    if env.internal:
        reasons.append("solution_failed:api_internal_error")
    if info["end"] not in ("user_done", "max_user_turns"):
        reasons.append(f"end_{info['end']}")
    if fails:
        reasons.append("verify_failed")
    from .common import lang_problems_conv

    reasons += lang_problems_conv(conv, (item.get("facets") or {}).get("lang"))
    stats["api_calls"] = env.calls
    rec.update(conversation=conv, tools=schemas, verify={"ok": not fails, "failures": fails[:5],
                                                         "segments": info["segments"], "end": info["end"]},
               stats=stats, usage=usage, keep=not reasons, drop_reasons=reasons,
               filter={"ok": not reasons, "reasons": reasons})
    if getattr(user, "meta", None):                     # generation-time typo noise (common.NoisyUser)
        rec["meta"]["user_noise"] = user.meta
    return finish(rec, item, design_usage, opening=(next((m["content"] for m in conv if m["role"] == "user"), ""))[:300],
                  system_head=d.system[:200])


async def design_validated(item: Mapping, ctx, cfg, kind: str | None = None, suffix: str = "",
                           extra_parse=None):
    """Design + validation (+ repair turns) -> (Design | None, why, info, usage)."""
    from oellm_autoexp.traces.synth.common import Usage

    from .common import design_loop

    u = Usage()
    heldout = Heldout.load(cfg.heldout)

    def parse(text):
        d, why = parse_design(text)
        if d is not None and extra_parse is not None:
            extra_parse(d, text)
        return d, why

    async def check(d):
        ok, why, info = await validate(d, item, sandbox_cfg=cfg.sandbox, heldout=heldout, timeout=cfg.call_timeout_s)
        return (d if ok else None), why, info

    d, _v, why, info, _r = await design_loop(ctx, cfg, item, design_prompt(item, kind) + suffix, parse, check, u)
    return d, why, info, u


async def run_item(item: Mapping, ctx, cfg) -> dict | list[dict]:
    """``cfg.sessions_per_design`` > 1: further conversations over the same validated design, each with another user
    persona from the taxonomy (amortizes the design cost; the scenario goal stays)."""
    import asyncio

    d, why, info, u = await design_validated(item, ctx, cfg)
    if d is None:
        return drop_record(GEN, item, [why], usage_tool_format(u), validation=info)
    k = max(1, int(getattr(cfg, "sessions_per_design", 1)))
    personas = [None] + [variant_persona(item, v) for v in range(1, k)]
    recs = await asyncio.gather(*(converse_api(d, item, ctx, cfg, gen=GEN, design_usage=usage_tool_format(u) if v == 0
                                               else {}, extra_meta={"validation": info, "variant": v}, variant=v,
                                               persona=personas[v]) for v in range(k)))
    return recs[0] if k == 1 else list(recs)


def variant_persona(item: Mapping, v: int) -> str:
    from .facets import load_taxonomy, persona

    return persona(load_taxonomy(), random.Random(stable_hash(item["id"], "variant", v)))


_ = (random, Any)
__all__ = ["run_item", "design_validated", "validate", "parse_design", "Design", "ApiEnv", "converse_api", "schemas_of",
           "HOST", "GEN", "KIND_DESC"]
