"""Shared pieces of the session families: design parsing, sandboxed execution of teacher code, the solve stage
(``env_followups.run_env_session`` with the synthgen teachers), records, hygiene (held-out signatures)."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from oellm_autoexp.traces.schema import stable_hash

# ------------------------------------------------------------------------------------------------ parsing

_FILE = re.compile(r'<file\s+(?:name|path)\s*=\s*["\']?([^"\'>\s]+)["\']?\s*>[ \t]*\n?(.*?)</file>', re.S)
_FENCE_ONLY = re.compile(r"^\s*```[\w+-]*\s*\n(.*?)\n```\s*$", re.S)


_FILE_OPEN = re.compile(r'<file\s+(?:name|path)\s*=\s*["\']?([^"\'>\s]+)["\']?\s*>[ \t]*\n?')
_BLOCK_END = re.compile(r"</file>|(?=<file\s+(?:name|path)\s*=)|(?=^<(?:questions|system_prompt|scenario|reference|"
                        r"reference_reply|must_mention|violation|feature_request|bug_report|plan_request|task)>)", re.M)
_FENCE_HEAD = re.compile(r"^\s*```[\w+-]*\s*\n(.*?)(?:\n```\s*)?$", re.S)


def parse_files(text: str) -> dict[str, str]:
    """``<file name="a/b.py">...</file>`` blocks -> {path: text}. Tolerant: a block also ends at the next ``<file``
    or top-level tag (a missing ``</file>``); a fenced code block body is unwrapped. Later blocks with the same path
    win (a model that rewrites a file keeps the last version)."""
    out: dict[str, str] = {}
    text = text or ""
    pos = 0
    while True:
        m = _FILE_OPEN.search(text, pos)
        if not m:
            break
        e = _BLOCK_END.search(text, m.end())
        body = text[m.end(): e.start() if e else len(text)]
        pos = (e.end() if e and e.group(0) else (e.start() if e else len(text)))
        pos = max(pos, m.end())
        f = _FENCE_ONLY.match(body) or _FENCE_HEAD.match(body)
        if f:
            body = f.group(1).rstrip("`").rstrip() + "\n"
        out[m.group(1).strip()] = body if body.endswith("\n") else body + "\n"
    return out


def parse_tag(text: str, tag: str) -> str | None:
    """The content of the LAST ``<tag>...</tag>`` (outside file blocks), stripped; None if absent."""
    t = _FILE.sub("", text or "")
    ms = list(re.finditer(rf"<{tag}>\s*(.*?)\s*</{tag}>", t, re.S))
    return ms[-1].group(1).strip() if ms else None


def parse_json_tag(text: str, tag: str) -> Any:
    from oellm_autoexp.traces.synth.common import parse_json

    raw = parse_tag(text, tag)
    return parse_json(raw) if raw is not None else None


def safe_relpath(p: str) -> bool:
    """A workspace-relative path without traversal / absolute / hidden-dir components."""
    if not p or p.startswith(("/", "~")) or "\\" in p:
        return False
    parts = Path(p).parts
    return all(x not in ("..", ".", "") and not x.startswith(".") for x in parts)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def norm_ws(text: str) -> str:
    return " ".join((text or "").split()).casefold()


# ------------------------------------------------------------------------------------------------ usage / records


def usage_tool_format(u) -> dict:
    """synth ``Usage`` (role -> prompt / completion / cached) -> the tool-record layout (role -> prompt_tokens /
    completion_tokens / requests)."""
    out: dict = {}
    for role, d in (u.to_dict() if hasattr(u, "to_dict") else dict(u or {})).items():
        out[role] = {"prompt_tokens": int(d.get("prompt", 0)), "completion_tokens": int(d.get("completion", 0)),
                     "requests": int(d.get("requests", 1))}
    return out


def merge_usage(dst: dict, src: Mapping) -> dict:
    for role, d in (src or {}).items():
        acc = dst.setdefault(role, {})
        for k, v in d.items():
            acc[k] = int(acc.get(k, 0)) + int(v or 0)
    return dst


def drop_record(gen: str, item: Mapping, reasons: Sequence[str], usage: Mapping | None = None, **meta) -> dict:
    return {"id": f"{item['id']}:{gen}", "item_id": str(item["id"]), "generator": gen, "keep": False,
            "error": None, "drop_reasons": list(reasons), "usage": dict(usage or {}),
            "meta": {"kind": gen, "family": gen, "facets": item.get("facets"), **meta}}


# ------------------------------------------------------------------------------------------------ sandbox


@dataclasses.dataclass
class ExecOut:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    files: dict          # workspace snapshot after the command (path -> bytes; None = over max_file_bytes)

    def text(self, path: str) -> str | None:
        b = self.files.get(path)
        try:
            return b.decode("utf-8") if b is not None else None
        except UnicodeDecodeError:
            return None


async def exec_files(files: Mapping[str, str], script: str, *, sandbox_cfg: Mapping | None = None,
                     timeout: float = 60.0, snapshot: bool = True, max_file_bytes: int = 4 << 20,
                     include_hidden: bool = False) -> ExecOut:
    """Write ``files`` into a fresh workspace, run ``script`` (bash) in the sandbox, snapshot, clean up. Teacher
    code only ever runs here (never in-process). ``include_hidden``: dot files / dirs in the snapshot too."""
    from oellm_autoexp.rl.sandbox import Workspace, shared_sandbox

    cfg = dict(sandbox_cfg or {})
    cfg.setdefault("timeout_s", timeout)
    cfg.setdefault("cpu_time_s", int(timeout))
    sb = shared_sandbox(cfg)
    ws = Workspace.create(cfg.get("workspace_root"), files=dict(files))
    try:
        res = await sb.run_bash(script, ws, timeout=timeout)
        snap: dict = {}
        if snapshot:
            for p in ws.iter_files(include_hidden=include_hidden):
                rel = p.relative_to(ws.root).as_posix()
                if rel.startswith(".tmp/") or "__pycache__" in rel or not p.is_file() or p.is_symlink():
                    continue
                snap[rel] = p.read_bytes() if p.stat().st_size <= max_file_bytes else None
    finally:
        ws.cleanup()
    return ExecOut(res.ok, res.returncode, res.stdout, res.stderr, res.timed_out, snap)


# ------------------------------------------------------------------------------------------------ held-out hygiene


@dataclasses.dataclass
class Heldout:
    """Signatures of the capeval held-out tool items that generated items must not reuse: file bodies
    (sha256[:20] of bodies >= 64 bytes, not README; cool2t_items.py ``file_sigs``), normalized prompts, page URLs
    (web / browser items) and names (tools / domains). ``load(path)``: the builder's distinguishing
    ``_heldout/sigs.json`` ({"prompts", "files"[, "urls", "names"]}) or a capeval directory with
    ``tool_heldout_*.jsonl`` (scanned here, all signatures). Empty = no exclusion (tests, local probes)."""

    files: set = dataclasses.field(default_factory=set)
    prompts: set = dataclasses.field(default_factory=set)
    urls: set = dataclasses.field(default_factory=set)
    names: set = dataclasses.field(default_factory=set)

    @staticmethod
    def file_sig(body: str | bytes) -> str:
        b = body if isinstance(body, bytes) else body.encode("utf-8", "replace")
        return hashlib.sha256(b).hexdigest()[:20]

    @classmethod
    def load(cls, path: str | None) -> "Heldout":
        """Cached per path (a fleet client loads it once, not per item)."""
        return _load_heldout(str(path or ""))

    @classmethod
    def _load(cls, path: str | None) -> "Heldout":
        p = Path(os.path.expandvars(path)) if path else None
        if p is None or not p.exists():
            return cls()
        if p.is_dir():
            h = cls()
            for f in sorted(p.glob("tool_heldout_*.jsonl")):
                for line in f.read_text().splitlines():
                    if line.strip():
                        h._scan(json.loads(line))
            return h
        d = json.loads(p.read_text())
        return cls(set(d.get("files") or []), {norm_ws(x) for x in d.get("prompts") or []},
                   set(d.get("urls") or []), {str(n).casefold() for n in d.get("names") or []})

    def _scan(self, obj) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("prompt", "question") and isinstance(v, str) and len(v) >= 20:
                    self.prompts.add(norm_ws(v))
                elif k == "files" and isinstance(v, dict):
                    for name, body in v.items():
                        if isinstance(body, str) and len(body.encode()) >= 64 and \
                                name.rsplit("/", 1)[-1] not in ("README.md", "README.txt"):
                            self.files.add(self.file_sig(body))
                elif isinstance(v, str) and v.startswith(("http://", "https://")):
                    self.urls.add(v)
                if isinstance(v, (dict, list)):
                    self._scan(v)
        elif isinstance(obj, list):
            for v in obj:
                if isinstance(v, str) and v.startswith(("http://", "https://")):
                    self.urls.add(v)
                else:
                    self._scan(v)

    def __bool__(self) -> bool:
        return bool(self.files or self.prompts or self.urls or self.names)

    def hits(self, files: Mapping[str, str | bytes | None] = (), prompts: Sequence[str] = (),
             urls: Sequence[str] = (), names: Sequence[str] = ()) -> list[str]:
        out = []
        for p, t in dict(files or {}).items():
            if t and len(t) >= 64 and p.rsplit("/", 1)[-1] not in ("README.md", "README.txt") and \
                    self.file_sig(t) in self.files:
                out.append(f"file:{p}")
        out += [f"prompt:{p[:40]}" for p in prompts if norm_ws(p) in self.prompts]
        out += [f"url:{u}" for u in urls if u in self.urls]
        out += [f"name:{n}" for n in names if str(n).casefold() in self.names]
        return out


@functools.lru_cache(maxsize=4)
def _load_heldout(path: str) -> Heldout:
    return Heldout._load(path or None)


# The capeval planning eval runs a mock project-management API (chatevals/agentic.py PL_TOOLS); generated planning /
# API domains must not reuse it (blind_spots.md §3: our held-out env splits stay disjoint).
PLANNING_EVAL_TOOLS = frozenset({"lookup_user", "lookup_project", "create_ticket", "assign_ticket", "add_label",
                                 "set_due_date", "send_message"})
PLANNING_EVAL_WORDS = ("project tracker", "project-management", "project management", "ticket tracker",
                       "issue tracker")


# ------------------------------------------------------------------------------------------------ solve stage

SYSTEM_VARIANTS = (
    None,   # = agentic.DEFAULT_TOOL_SYSTEM
    "You are an assistant with access to a sandboxed workspace at /workspace and a set of tools. Inspect before you "
    "act, use the tools to compute or check things instead of guessing, and answer when the request is done. When "
    "the user asks for a short final answer, put it in <answer></answer> tags.",
    "You help the user with tasks in their workspace (/workspace). Use the available tools to read files, run code "
    "and verify results. Keep your final replies concise. Short answers go inside <answer></answer> tags.",
    "You are a careful technical assistant. You can call tools to work in /workspace. If a tool call fails, read the "
    "error, fix the cause and try again. Give the final answer without a tool call; if a short answer is requested, "
    "wrap it in <answer></answer>.",
    "Assistant for data and code work. Tools give you a shell, Python and file access in /workspace. Work step by "
    "step, check intermediate results, and report what you found. Put requested short answers in "
    "<answer></answer> tags.",
)


# ------------------------------------------------------------------------------------------------ user language

LANG_NOTE = ("\n\nLanguage: the user writes in {lang}. Write every message of the user (and any follow-up) in {lang}, "
             "naturally, as a native speaker would; file contents, code and identifiers stay as they would be for "
             "such a user.")


def lang_design_note(facets: Mapping | None, template: str = LANG_NOTE) -> str:
    """The designer-prompt suffix of a ``lang`` facet (rc_longctx_tools_wave2.md §4.2); "" without one or for
    English, so the prompts of items without the facet are byte-identical."""
    lang = (facets or {}).get("lang")
    if not lang or lang == "en":
        return ""
    from oellm_autoexp.traces.synth.common import lang_name

    return template.format(lang=lang_name(lang))


def lang_problems_conv(conv: Sequence[Mapping], lang: str | None) -> list[str]:
    """``lang:<x>`` when a user turn or the final assistant reply of a session is not in ``lang`` (LID on prose;
    tool results and system prompts are not checked). [] without a lang facet or for English."""
    if not lang or lang == "en":
        return []
    from oellm_autoexp.traces.synth.common import lang_problems

    texts = [str(m.get("content") or "") for m in conv if m.get("role") == "user"]
    finals = [m for m in conv if m.get("role") == "assistant" and str(m.get("content") or "").strip()
              and not m.get("tool_calls")]
    if finals:
        texts.append(str(finals[-1]["content"]))
    for t in texts:
        p = [x for x in lang_problems(t, lang, check_script=False) if x.startswith("lang:")]
        if p:
            return [p[0]]
    return []


def lang_check(rec: dict, item: Mapping) -> dict:
    """Drop a solved session (``lang:<x>``) whose user turns / final reply miss the item's ``lang`` facet."""
    p = lang_problems_conv(rec.get("conversation") or [], (item.get("facets") or {}).get("lang"))
    if p:
        rec["drop_reasons"] = list(rec.get("drop_reasons") or []) + p
        rec["keep"] = False
    return rec


def pick(seq: Sequence, *key) -> Any:
    return seq[stable_hash(*key) % len(seq)]


def tool_teacher(teacher, client_config: str | None = None):
    """A ``generate.TeacherConfig`` for the tool loop, from the synthgen teacher (``synth.common.Teacher``): the
    client config's entry of that name (send_reasoning, repo, revision), else the teacher's own settings."""
    from oellm_autoexp.traces.generate import TeacherConfig

    from ..teacher import client_config as load_cc

    entry: dict = {}
    for path in [p for p in (client_config, "config/posttrain/traces/synth_v0.yaml") if p]:
        for t in (load_cc(path).get("teachers") or []):
            if t.get("name") == teacher.name:
                entry = {k: v for k, v in t.items() if k != "serve"}
                break
        if entry:
            break
    model = getattr(teacher.client, "model", None) or entry.get("model") or "teacher"
    return TeacherConfig(name=teacher.name, model=model, base_urls=list(entry.get("base_urls") or ["http://x"]),
                         repo=entry.get("repo"), revision=entry.get("revision"), engine=entry.get("engine"),
                         sampling=dict(teacher.sampling), extra_body=dict(teacher.extra_body),
                         send_reasoning=bool(entry.get("send_reasoning", True)))


def user_simulator(aux, max_tokens: int = 2048):
    from oellm_autoexp.traces.user_sim import UserSimulator

    body = dict(aux.extra_body)
    for k, v in aux.think_off.items():
        body[k] = {**body.get(k, {}), **v} if isinstance(v, dict) else v
    return UserSimulator(aux.client, {"temperature": 0.8, "top_p": 0.95, "max_tokens": max_tokens}, body)


async def solve_session(session: Mapping[str, Any], ctx, *, gen: str, env: Mapping | None = None,
                        sandbox_cfg: Mapping | None = None, web=None, client_config: str | None = None,
                        wrap_toolset: Callable | None = None, system: str | None = None, if_turns=None,
                        lang: str | None = None, plan_key: str | None = None, noise_variant: int = 0) -> dict:
    """The teacher (as the assistant) solves a session (tool_sessions.py layout) with real tools; every segment is
    verified (``env_followups.run_env_session``). Returns the tool record (``generator`` = ``gen``).

    ``if_turns`` (ifturns.IfTurnsConfig, share > 0): user instructions added / revoked / overridden across the turns,
    checked on every later reply and tool call (mt_noise_intent.md §1); ``plan_key`` (default the session id) keys
    the plan, so several solves of one design get the same instructions. ``ctx.user_noise``: generation-time typo
    noise on the user turns (usernoise.py). ``lang``: the user's language facet. Both off = the session as before."""
    from oellm_autoexp.traces.env_followups import EnvConfig, run_env_session

    from . import ifturns as IT

    plan = None
    if if_turns is not None and float(getattr(if_turns, "share", 0) or 0) > 0:
        plan = IT.plan_session(str(plan_key or session["id"]), str(session.get("family") or gen),
                               len(session["segments"]), if_turns, session["segments"], base_lang=lang or "en")
        session = IT.apply_plan(session, plan)
    session, noise_meta = noise_session(session, ctx, lang=lang or "en", key=str(plan_key or session["id"]),
                                        variant=int(noise_variant))
    ecfg = EnvConfig.from_dict({"rephrase": False, "free_followup": 0.0, **dict(env or {})})
    if system:
        ecfg = dataclasses.replace(ecfg, system=system)
    sb = dict(sandbox_cfg or {})
    rec = await run_env_session(session, tool_teacher(ctx.teacher, client_config), ctx.teacher.client, ecfg,
                                user_simulator(ctx.aux), sb, web, None, seed=int(ctx.seed),
                                wrap_toolset=wrap_toolset)
    rec["generator"] = gen
    rec.setdefault("meta", {})["family"] = gen
    rec["meta"]["kind"] = gen
    if plan is not None:
        probs, res = IT.check_conversation(rec.get("conversation") or [], plan) if rec.get("conversation") else ([], [])
        rec["meta"]["if_turns"] = {**IT.summary(plan), "results": res}
        if probs and rec.get("keep"):
            rec["keep"] = False
            rec["drop_reasons"] = list(rec.get("drop_reasons") or []) + probs
    if noise_meta is not None:
        rec["meta"]["user_noise"] = noise_meta
    return rec


def noise_session(session: Mapping[str, Any], ctx, *, lang: str = "en", key: str = "",
                  variant: int = 0) -> tuple[dict, dict | None]:
    """Generation-time typo noise (``ctx.user_noise``) on the segment prompts (must-keep strings protected).
    ``variant`` (sample index) gives every solve of one design its own noise style."""
    cfg = getattr(ctx, "user_noise", None)
    if cfg is None or not getattr(cfg, "enabled", False):
        return dict(session), None
    from ..usernoise import merge_meta, noise_user_text

    segs, meta = [], None
    for k, seg in enumerate(session["segments"]):
        text, m = noise_user_text(cfg, seg["prompt"], key=key or str(session["id"]), lang=lang, turn=k,
                                  protect=[str(x) for x in seg.get("must_keep") or []], variant=int(variant))
        segs.append({**seg, "prompt": text})
        meta = merge_meta(meta, m)
    return {**session, "segments": segs}, meta


class NoisyUser:
    """Generation-time typo noise (``ctx.user_noise``) on the turns a user simulator writes (api / recovery families);
    everything else goes to the wrapped simulator. ``meta``: the merged usernoise record (None = nothing changed)."""

    def __init__(self, user, cfg, key: str, lang: str = "en"):
        self.user, self.cfg, self.key, self.lang = user, cfg, key, lang or "en"
        self.turn = 0
        self.meta: dict | None = None

    def __getattr__(self, name):
        return getattr(self.user, name)

    async def next_message(self, system, conversation, seed=None):
        from ..usernoise import merge_meta, noise_user_text

        ut = await self.user.next_message(system, conversation, seed=seed)
        if not ut.done and ut.text:
            new, m = noise_user_text(self.cfg, ut.text, key=self.key, lang=self.lang, turn=self.turn)
            if m is not None:
                self.meta = merge_meta(self.meta, m)
                ut = dataclasses.replace(ut, text=new)
            self.turn += 1
        return ut


def noisy_user(user, ctx, key: str, lang: str | None = None):
    """``user`` wrapped in :class:`NoisyUser` when the task has generation-time noise, else ``user`` itself."""
    cfg = getattr(ctx, "user_noise", None)
    if cfg is None or not getattr(cfg, "enabled", False):
        return user
    return NoisyUser(user, cfg, key, lang or "en")


def finish(rec: dict, item: Mapping, design_usage: Mapping, **meta) -> dict:
    """Attach the design cost and the facets to a solve record."""
    merge_usage(rec.setdefault("usage", {}), design_usage)
    m = rec.setdefault("meta", {})
    m["facets"] = item.get("facets")
    m.update(meta)
    return rec


# ------------------------------------------------------------------------------------------------ design loop

REPAIR = ("The automatic check of your design failed: {problem}\n\nFix the problem and return the COMPLETE corrected "
          "design again, in exactly the same format (all parts with their tags / <file name=\"...\"> blocks, not only "
          "the changed ones). Reply with the design only, no analysis.")
UNREPAIRABLE = ("hidden_heldout", "design_invalid:length", "design_invalid:request", "no_task:cluster")
QUOTE_HINT = ("an evidence quote is not a verbatim fragment of the page it names; copy quotes character by character "
              "from the page text shown")


def describe_problem(why: str, info: Mapping | None) -> str:
    info = dict(info or {})
    extra = []
    for k in ("stderr", "init", "internal", "schema", "arg_problem", "reference_failures", "untouched_failures",
              "decline_failures", "feature_ref", "base", "trivial", "log", "test_output"):
        if info.get(k):
            extra.append(f"{k}: {str(info[k])[-900:]}")
    hint = {
        "trivial_answer": "an answer can be read directly from the data or the question; make the questions need "
                          "a real computation over the cleaned data",
        "trivial_check": "check() returns no failures for the UNCHANGED initial state with an empty transcript; it "
                         "must check the state change the goal requires",
        "trivial_feature": "the feature tests already pass on the base code; they must test the new feature",
        "few_cases": "the hidden test suite is too small",
        "no_task:bug": "no bug candidate breaks a hidden test; write a bug that a hidden test detects",
        "no_agreement": QUOTE_HINT,
        "trivial_single_page": "the main question must need facts from at least two different pages",
    }.get(why if why in ("trivial_single_page",) else why.split(":")[0] if why.startswith(("trivial", "no_agreement"))
          else why, "")
    return f"{why}{(' -- ' + hint) if hint else ''}" + ("\n" + "\n".join(extra) if extra else "")


async def design_loop(ctx, cfg, item: Mapping, prompt: str, parse, validate, u) -> tuple[Any, Any, str, dict, int]:
    """Teacher design + sandbox validation, with ``cfg.repair_rounds`` repair turns (the failure is sent back).
    ``parse(text) -> (design | None, why)``, ``validate(design) -> (result | None, why, info)`` (async).
    Returns (design, result, why, info, rounds used)."""
    msgs = [{"role": "user", "content": prompt}]
    info: dict = {}
    first_raw = ""
    why = ""
    rounds = int(getattr(cfg, "repair_rounds", 0))
    for r in range(rounds + 1):
        rep = await ctx.teacher.ask(msgs, think=cfg.design_think, key=(str(item["id"]), "design", r), usage=u,
                                    role="designer", max_tokens=cfg.design_max_tokens)
        if rep.error or rep.finish_reason == "length":
            return None, None, "design_invalid:" + ("length" if not rep.error else "request"), info, r
        d, why = parse(rep.content)
        info = {}
        if d is None:
            info["raw_head"] = (rep.content or "")[:600]
            info["raw_tail"] = (rep.content or "")[-300:]
            if r == 0:
                first_raw = info["raw_head"]
        if d is not None:
            v, why, info = await validate(d)
            if v is not None:
                return d, v, "", {**info, "repair_rounds": r}, r
        if r >= rounds or why in UNREPAIRABLE:
            break
        msgs = msgs + [{"role": "assistant", "content": rep.content},
                       {"role": "user", "content": REPAIR.format(problem=describe_problem(why, info))}]
    if first_raw:
        info["raw0_head"] = first_raw
    return None, None, why, {**info, "repair_rounds": r}, r


__all__ = ["parse_files", "parse_tag", "parse_json_tag", "safe_relpath", "exec_files", "ExecOut", "Heldout",
           "solve_session", "noise_session", "noisy_user", "NoisyUser", "tool_teacher", "user_simulator", "drop_record", "usage_tool_format",
           "merge_usage",
           "SYSTEM_VARIANTS", "pick", "finish", "design_loop", "PLANNING_EVAL_TOOLS", "PLANNING_EVAL_WORDS", "sha", "norm_ws"]
