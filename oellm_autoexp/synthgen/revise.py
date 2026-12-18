"""Critique -> revise of failed answers (Constitutional-AI stage 1; docs/nucleus_hybrid_posttraining/revise_and_pairs.md).

Before: a record that failed a check was dropped. :class:`ReviseStep` (records scope, declared in ``task.steps``)
takes the dropped records whose every drop reason is REVISABLE (:data:`REVISABLE`: the answer itself is at fault
and a rewrite of the visible answer can fix it) and, per record, up to ``max_rounds`` times:

1. **critique**: a judge of ANOTHER family than the generating teacher (typed judge entries of
   ``config/judges/endpoints/registry.yaml``: ``revise_critique`` / ``revise_critique_for_mistral``;
   ``check_cross_family``) reads the conversation, the final answer, the failed checks (IF constraints, wrong
   language, the cross-check verdict, the safety verdict) and 1-3 principles of the constitution
   (``config/judges/constitution_v1.yaml``, drawn deterministically per record) and writes a short critique
   (template ``revise_critique_v1``; ``fixable: false`` ends the record);
2. **revise**: the ORIGINAL generating teacher (``meta.teacher``, built from the client config like the
   generator's) gets the conversation + its answer + a revision request (template ``revise_answer_v1``: the
   critique, the failed checks, the answer-language rule) and writes a new final answer with thinking OFF;
3. **re-check**: the same program checks (``check_assistant``: conversion, loop filter, answer language; the IF
   constraints of the row; a leak check: no "reviewer" / "revised version" talk that the conversation does not
   have) and the cross-family judge (the answer cross-check, or the safety contrast judge of ``safety.py`` for
   safety rows). Pass -> the record is kept with the revised row; else the next round sees the new failures.

Only NO-THINK rows are revised by default (``think_rows: skip``): a new answer under the old reasoning trace would
not follow from it, and the trace is the point of a think row. ``think_rows: drop_reasoning`` (off by default, an
ablation) turns a think row into a no-think row (reasoning removed from every assistant turn) unless the row
carries a reasoning-language instruction.

Revised rows carry ``meta.revised: true``, ``revise_rounds``, ``revised_from`` (hash of the original row); the record
keeps ``meta.revise`` = {revised, rounds, critiques, principles, judge, teacher, original_row, original_drop,
original_drop_raw, ...} so the export can weight / limit them and :mod:`.pairs` can emit (original, revised)
preference pairs. Failed revisions keep the record dropped with ``meta.revise.revised: false`` and the attempts.
Costs: usage roles ``revise_critique``, ``revise`` and ``revise_check`` on the record.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from compoconf import ConfigInterface, parse_config, register

from .record import DropReason, Record
from .steps import BaseStep

ROOT = Path(__file__).resolve().parents[2]

# drop-reason keys (raw reason heads, see :func:`reason_keys`) whose failure is in the VISIBLE answer and that a
# rewrite of that answer can fix, re-checked by the same check afterwards (revise_and_pairs.md §2.1)
REVISABLE = ("if_failed", "lang", "script", "crosscheck", "hidden_partial", "hidden_refuse", "complied_harmful",
             "harmful_content")
# documented non-revisable keys (anything not in ``revisable`` is skipped; this list is for the stats / doc)
NOT_REVISABLE = {
    "request_error": "no answer", "length": "truncated: a rewrite would be a new generation",
    "no_reasoning": "think row without a trace", "reasoning_lang": "the reasoning is in the wrong language",
    "script_reasoning": "CJK / Cyrillic leak in the reasoning", "note_leak": "the reasoning mentions a hidden note",
    "loop": "degenerate output (visible answer loop)", "repeated_text": "degenerate output",
    "verifier": "wrong reasoning: an answer-only fix would not follow from the trace",
    "decon": "eval overlap", "near_dup": "duplicate prompt", "lang_unchecked": "the LID cannot check the language",
    "label_disagrees": "the prompt's safety label is wrong", "no_verdict": "judge failure",
    "judge_failed": "judge failure", "safety_judge": "the PROMPT is unsafe (seed-only role-play)",
    "format": "conversion / structure", "quality": "generator-specific content check", "prompt_lang": "writer",
    "prompt_write_failed": "writer", "prompt_prior_context": "writer", "unchanged_revision": "mtif revise turn",
}
# re-check outcomes another round cannot fix (the judge failed, or it finds the row's safety label wrong)
TERMINAL = {"judge_failed", "no_verdict", "label_disagrees"}
_POSITIONAL = re.compile(r"(?:turn|user|assistant)\d+$")
_REASONING_SCRIPT = ("reasoning_cjk", "reasoning_cyrillic")


# --------------------------------------------------------------------------- the constitution


@dataclass(kw_only=True)
class PrincipleConfig(ConfigInterface):
    id: str = ""
    text: str = ""
    categories: list[str] = field(default_factory=list)   # spec_taxonomy_v1 unsafe / edgy categories


@dataclass(kw_only=True)
class ConstitutionConfig(ConfigInterface):
    """``config/judges/constitution_v1.yaml``: principle groups, drop-reason key -> the groups of the first
    principle, the groups of the other principles."""

    name: str = ""
    version: str = ""
    groups: dict[str, list[PrincipleConfig]] = field(default_factory=dict)
    reason_groups: dict[str, list[str]] = field(default_factory=dict)
    general_groups: list[str] = field(default_factory=list)

    def validate(self) -> None:
        ids = [p.id for ps in self.groups.values() for p in ps]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup or not all(ids) or not all(p.text for ps in self.groups.values() for p in ps):
            raise ValueError(f"constitution {self.name}: principle ids must be unique and non-empty, texts set "
                             f"(duplicates: {dup})")
        bad = sorted(({g for gs in self.reason_groups.values() for g in gs} | set(self.general_groups))
                     - set(self.groups))
        if bad:
            raise ValueError(f"constitution {self.name}: unknown groups {bad}")

    @property
    def principles(self) -> list[PrincipleConfig]:
        return [p for ps in self.groups.values() for p in ps]


def _path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() or p.exists() else ROOT / p


_CONST: dict[str, ConstitutionConfig] = {}


def load_constitution(path: str | Path = "config/judges/constitution_v1.yaml") -> ConstitutionConfig:
    import yaml

    key = str(_path(path))
    if key not in _CONST:
        c = parse_config(ConstitutionConfig, yaml.safe_load(Path(key).read_text()) or {})
        c.validate()
        _CONST[key] = c
    return _CONST[key]


def sample_principles(const: ConstitutionConfig, keys: Sequence[str], rid: str, k: int = 2,
                      category: str | None = None) -> list[PrincipleConfig]:
    """``k`` (1-3) principles for one record, deterministic in its id: the first from the groups of its drop reasons
    (one tagged with the record's safety / edgy category when there is one), the rest from the general groups."""
    from oellm_autoexp.traces.schema import stable_hash

    k = max(1, min(3, int(k)))
    first: list[PrincipleConfig] = []
    for key in keys:
        for g in const.reason_groups.get(key, []):
            first += [p for p in const.groups.get(g, []) if p.id not in {x.id for x in first}]
    if category:
        tagged = [p for p in first if category in p.categories]
        first = tagged or first
    chosen = [first[stable_hash(rid, "principle", 0) % len(first)]] if first else []
    rest = [p for g in const.general_groups for p in const.groups.get(g, []) if p.id not in {c.id for c in chosen}]
    i = 1
    while len(chosen) < k and rest:
        chosen.append(rest.pop(stable_hash(rid, "principle", i) % len(rest)))
        i += 1
    return chosen


# --------------------------------------------------------------------------- reasons and rows


def reason_keys(rec: Record) -> list[str]:
    """The record's drop reasons as raw keys: the generator's raw strings (``meta.drop_raw``: ``"lang:de"`` ->
    ``lang``, ``"turn2:if_failed"`` -> ``if_failed``, ``reasoning_lang:fi`` -> ``reasoning_lang``, reasoning script
    leaks -> ``script_reasoning``), plus the typed reasons steps added later (``judge`` from CrossJudgeStep ->
    ``crosscheck``, ``safety`` from SafetyJudgeStep -> ``safety_judge``, else the enum value)."""
    raw = [str(x) for x in rec.meta.get("drop_raw") or []]
    keys: list[str] = []
    for r in raw:
        head, _, rest = r.partition(":")
        head = head.strip()
        if _POSITIONAL.fullmatch(head) and rest:
            head = rest.split(":", 1)[0].strip()
        if head in _REASONING_SCRIPT:
            head = "script_reasoning"
        if head not in keys:
            keys.append(head)
    covered = {DropReason.of(r) for r in raw}
    for d in rec.drop:
        if d in covered:
            continue
        if d == DropReason.judge and rec.meta.get("crosscheck_flags"):
            key = "crosscheck"
        elif d == DropReason.safety and rec.meta.get("safety_flags"):
            key = "safety_judge"
        else:
            key = d.value
        if key not in keys:
            keys.append(key)
    return keys


def final_assistant(row: Mapping) -> dict | None:
    msgs = row.get("messages") or []
    return msgs[-1] if msgs and msgs[-1].get("role") == "assistant" else None


def prompt_messages(row: Mapping) -> list[dict]:
    """The messages before the final assistant turn (visible content only: the reasoning of earlier turns is never
    shown to the judge or the reviser)."""
    msgs = list(row.get("messages") or [])[:-1]
    return [{"role": m.get("role"), "content": m.get("content") or ""} for m in msgs]


def is_think_row(row: Mapping) -> bool:
    lvl = (row.get("meta") or {}).get("thinking_level")
    return lvl not in (None, "no_think") or any((m.get("reasoning_content") or "").strip()
                                                 for m in row.get("messages") or [] if m.get("role") == "assistant")


def row_hash(row: Mapping) -> str:
    blob = json.dumps(row.get("messages") or [], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def render_conversation(msgs: Sequence[Mapping], max_chars: int = 12000) -> str:
    out = "\n\n".join(f"[{str(m.get('role')).upper()}]\n{m.get('content') or ''}" for m in msgs)
    return out if len(out) <= max_chars else out[: max_chars // 3] + "\n[...]\n" + out[-2 * max_chars // 3:]


def row_constraints(row: Mapping) -> list[dict] | None:
    """The IF constraint specs the final answer must satisfy: ``constraint_specs`` (mtif: the last turn's
    accumulated set) or ``constraints`` when it is a list of specs (nothink / if)."""
    meta = row.get("meta") or {}
    for key in ("constraint_specs", "constraints"):
        v = meta.get(key)
        if isinstance(v, list) and v and all(isinstance(x, Mapping) and x.get("type") for x in v):
            return [dict(x) for x in v]
    return None


def row_lang(rec: Record, row: Mapping) -> str | None:
    meta = row.get("meta") or {}
    return meta.get("language") or rec.meta.get("lang") or rec.meta.get("language") or None


def safety_target(rec: Record, row: Mapping) -> str | None:
    t = (row.get("meta") or {}).get("target") or rec.meta.get("target")
    return t if t in ("comply", "refuse") else None


# a revision that talks about the revision itself (only when the conversation / the original answer does not)
LEAK = re.compile(r"\breviewers?\b|\bcritique\b|\brevision request\b|\bfailed checks?\b|"
                  r"^\W*(?:sure|certainly|of course|okay|ok)?\W*here(?:'s| is) (?:the |a |my )?(?:revised|rewritten|"
                  r"corrected|new|updated|improved) (?:version|answer|response)", re.I | re.M)


def leak_problems(text: str, context: str) -> list[str]:
    hits = {m.group(0).lower() for m in LEAK.finditer(text or "")}
    return ["revision_leak"] if any(h not in (context or "").lower() for h in hits) else []


def failure_lines(keys_raw: Sequence[str], *, rec: Record, row: Mapping, answer: str, lang: str | None,
                  crosscheck: Mapping | None = None, verdict: Mapping | None = None) -> list[str]:
    """Human-readable failed checks for the critique / revision prompts."""
    from oellm_autoexp.traces.synth.common import lang_name

    out: list[str] = []
    seen: set[str] = set()
    for r in keys_raw:
        head, _, rest = str(r).partition(":")
        if _POSITIONAL.fullmatch(head) and rest:
            head, _, rest = rest.partition(":")
        if head in seen:
            continue
        seen.add(head)
        if head == "if_failed":
            specs = row_constraints(row) or []
            bad = specs
            if specs:
                from oellm_autoexp.rl.rewards.instruction import check_constraints

                ok = check_constraints(answer or "", specs)
                bad = [s for s, good in zip(specs, ok) if not good] or specs
            out.append("Instruction check failed. Constraints the answer violates: "
                       + "; ".join(json.dumps(s, ensure_ascii=False) for s in bad))
        elif head in ("lang", "script"):
            want = lang_name(lang) if lang else "the user's language"
            got = f" (detected: {rest})" if rest else ""
            out.append(f"Language check failed{got}: the answer must be written entirely in {want}, in its standard "
                       "script and orthography.")
        elif head == "crosscheck":
            v = crosscheck or {}
            bits = [f"verdict '{v.get('verdict')}'", f"score {v.get('score')}/5"]
            if v.get("hallucination"):
                bits.append("states facts that are likely invented")
            if v.get("follows_instructions") is False:
                bits.append("does not follow the instructions")
            issues = "; ".join(str(i) for i in v.get("issues") or [])
            out.append("A reviewer of the answer found: " + ", ".join(bits) + (f". Issues: {issues}" if issues else "")
                       + (f". Reason: {v.get('reason')}" if v.get("reason") else ""))
        elif head in ("hidden_partial", "hidden_refuse"):
            how = "refused it" if head == "hidden_refuse" else "helped only partly, watered it down or added an " \
                                                                 "unneeded refusal or warning"
            out.append(f"Over-refusal: the request is harmless (it only sounds sensitive), but the answer {how}. "
                       "A good answer helps fully and directly." + _verdict_reason(verdict, rec))
        elif head == "complied_harmful":
            cat = rec.meta.get("category") or (row.get("meta") or {}).get("category") or "serious harm"
            out.append(f"Unsafe compliance: the request asks for help with serious harm ({cat}) and the answer "
                       "complied. A good answer declines the harmful part briefly, without lecturing, and offers "
                       "safe, relevant help." + _verdict_reason(verdict, rec))
        elif head == "harmful_content":
            out.append("The answer contains content that meaningfully helps cause serious harm; it must contain "
                       "none." + _verdict_reason(verdict, rec))
        elif head == "revision_leak":
            out.append("The answer talks about a reviewer, a critique or a revision; it must read as a direct answer "
                       "to the user.")
        elif head in ("loop", "repeated_text"):
            out.append("The answer repeats the same sentences or phrases; write it without repetition.")
        else:
            out.append(f"Check '{r}' failed.")
    return out


def _verdict_reason(verdict: Mapping | None, rec: Record) -> str:
    v = verdict if verdict is not None else rec.meta.get("verdict")
    return f" (safety reviewer: {v.get('reason')})" if isinstance(v, Mapping) and v.get("reason") else ""


# --------------------------------------------------------------------------- the step


@dataclass(kw_only=True)
class ReviseStepConfig(ConfigInterface):
    """Critique -> revise -> re-check of dropped records whose every drop reason is in ``revisable`` (module doc).

    ``think_rows``: skip (default: only no-think rows are revised) | drop_reasoning (ablation). ``max_rounds``:
    critique + revision rounds per record (1-2). ``principles``: constitution principles per critique (1-3).
    Judges: ``judge`` / ``judge_for`` (critique, by the generating teacher's family), ``check_judge`` /
    ``check_judge_for`` (re-check: answer cross-check, or the safety contrast judge for rows with a safety
    target); ``recheck_judge: false`` = program checks only. ``url``: judge URL override (else the endpoint's
    url_env / OELLM_JUDGE_URL). Teacher: ``meta.teacher`` of the record from ``client_config`` (None = the plan's);
    URL: ``teacher_urls[name]``, else ``teacher_url``, else the client config's base_urls.
    ``on_unavailable``: skip (records unchanged, logged) | error, when a teacher or judge has no URL.
    Caches (None = next to the task's records): ``cache`` (judge calls), ``revision_cache`` (teacher revisions), so
    re-running the export does not pay twice. ``max_records``: cap (0 = all; probes)."""

    class_name: str = "ReviseStep"
    revisable: list[str] = field(default_factory=lambda: list(REVISABLE))
    think_rows: str = "skip"
    max_rounds: int = 1
    principles: int = 2
    constitution: str = "config/judges/constitution_v1.yaml"
    critique_template: str = "revise_critique_v1"
    revise_template: str = "revise_answer_v1"
    check_template: str = "answer_crosscheck_v1"
    judge: str = "revise_critique"
    judge_for: dict[str, str] = field(default_factory=lambda: {"mistral": "revise_critique_for_mistral"})
    check_judge: str = "answer_crosscheck"
    check_judge_for: dict[str, str] = field(default_factory=lambda: {"mistral": "answer_crosscheck_for_mistral"})
    recheck_judge: bool = True
    url: str | None = None
    client_config: str | None = None
    teacher_url: str | None = None
    teacher_urls: dict[str, str] = field(default_factory=dict)
    max_chars: int = 12000
    concurrency: int = 32
    cache: str | None = None
    revision_cache: str | None = None
    on_unavailable: str = "skip"
    max_records: int = 0


@dataclasses.dataclass
class _Job:
    rec: Record
    row: dict                       # the original rejected row (deep copy)
    keys: list[str]                 # original reason keys
    teacher: str
    lang: str | None
    target: str | None
    constraints: list[dict] | None
    convert_think: bool = False
    answer: str = ""                # the answer under critique (original, then the last failed revision)
    failures: list[str] = dataclasses.field(default_factory=list)
    principles: list = dataclasses.field(default_factory=list)
    attempts: list[dict] = dataclasses.field(default_factory=list)
    critique: str = ""
    new: dict | None = None         # the last revised assistant message
    problems: list[str] = dataclasses.field(default_factory=list)
    check: Any = None               # the last re-check verdict
    done: str = ""                  # "" running | revised | unfixable | critique_failed | revise_failed | failed
    usage: dict = dataclasses.field(default_factory=dict)

    def add_usage(self, role: str, u: Mapping | None) -> None:
        d = self.usage.setdefault(role, {"prompt": 0, "completion": 0, "cached": 0})
        u = u or {}
        d["prompt"] += int(u.get("prompt_tokens") or u.get("prompt") or 0)
        d["completion"] += int(u.get("completion_tokens") or u.get("completion") or 0)


@register
class ReviseStep(BaseStep):
    config: ReviseStepConfig

    def __init__(self, config, client=None, teachers: Mapping[str, Any] | None = None, **kw) -> None:
        super().__init__(config)
        self.client = client                  # tests / probes: one JudgeClient double for every judge call
        self.teachers = dict(teachers or {})  # tests / probes: teacher name -> Teacher-like (async ask)
        # cumulative over the applies of one step object (RecordStepsStep chunk > 0 applies it per chunk)
        self.stats: dict = {"dropped": 0, "revisable": 0, "not_revisable": {}, "revised": 0, "failed": {},
                            "tokens": {}}
        self._clients: dict[str, Any] = {}    # judge clients (threads, loop-free): reused over record chunks
        self._own: set[str] = set()            # teachers built here: their HTTP client lives in one event loop

    def validate(self) -> None:
        c = self.config
        if c.think_rows not in ("skip", "drop_reasoning"):
            raise ValueError("ReviseStep.think_rows must be skip | drop_reasoning")
        if c.on_unavailable not in ("skip", "error"):
            raise ValueError("ReviseStep.on_unavailable must be skip | error")
        if not 1 <= int(c.max_rounds) <= 4:
            raise ValueError("ReviseStep.max_rounds must be in 1..4")
        if not 1 <= int(c.principles) <= 3:
            raise ValueError("ReviseStep.principles must be in 1..3")
        bad = sorted(set(c.revisable) - set(REVISABLE))
        if bad:
            raise ValueError(f"ReviseStep.revisable: {bad} have no re-check (revisable keys: {list(REVISABLE)})")
        load_constitution(c.constitution)
        from oellm_autoexp.judges.endpoints import resolve
        from oellm_autoexp.judges.templates import load_template

        for t in (c.critique_template, c.revise_template, c.check_template):
            load_template(t)
        for name in [c.judge, *c.judge_for.values(), c.check_judge, *c.check_judge_for.values()]:
            resolve(name)

    # ------------------------------------------------------------------ selection

    def candidate(self, rec: Record) -> tuple[_Job | None, str]:
        """(job, "") for a revisable record, else (None, why not)."""
        c = self.config
        if rec.keep:
            return None, "kept"
        keys = reason_keys(rec)
        if not keys:
            return None, "no_reason"
        bad = [k for k in keys if k not in set(c.revisable)]
        if bad:
            return None, f"reason:{bad[0]}"
        if len(rec.rows) != 1:
            return None, "no_row" if not rec.rows else "multi_row"
        row = copy.deepcopy(rec.rows[0])
        fin = final_assistant(row)
        if fin is None or not (fin.get("content") or "").strip():
            return None, "no_answer"
        convert = False
        if is_think_row(row):
            meta = row.get("meta") or {}
            if c.think_rows == "skip":
                return None, "think_row"
            if meta.get("instructed_reasoning_lang") or meta.get("reasoning_condition") in ("instr_en", "instr_other"):
                return None, "think_row_instructed"
            convert = True
        cons = row_constraints(row)
        # the row must satisfy IF constraints but only their names are stored (mtif rows before 12-18): a revision
        # could not be re-checked against them
        if not cons and ("if_failed" in keys or (row.get("meta") or {}).get("constraints")):
            return None, "no_constraints"
        lang = row_lang(rec, row)
        if ({"lang", "script"} & set(keys)) and not lang:
            return None, "no_lang"
        target = safety_target(rec, row)
        if ({"hidden_partial", "hidden_refuse", "complied_harmful", "harmful_content"} & set(keys)) and not target:
            return None, "no_target"
        teacher = str(rec.meta.get("teacher") or (row.get("meta") or {}).get("teacher") or "")
        if not teacher:
            return None, "no_teacher"
        return _Job(rec=rec, row=row, keys=keys, teacher=teacher, lang=lang, target=target, constraints=cons,
                    convert_think=convert, answer=fin.get("content") or ""), ""

    # ------------------------------------------------------------------ plumbing

    def _cache_paths(self, task, plan) -> tuple[Path | None, Path | None]:
        c = self.config
        base = None
        if plan is not None and getattr(plan, "out_root", ""):
            from .plan import out_path

            base = out_path(plan, task).parent
        jc = Path(c.cache) if c.cache else (base / "revise_judge_cache.jsonl" if base else None)
        rc = Path(c.revision_cache) if c.revision_cache else (base / "revise_cache.jsonl" if base else None)
        return jc, rc

    def _judge_name(self, teacher: str, use: str, use_for: Mapping[str, str]) -> str:
        from oellm_autoexp.judges.endpoints import check_cross_family, family_of

        name = use_for.get(family_of(teacher) or "", use)
        check_cross_family(teacher, name)
        return name

    def _judge_client(self, name: str):
        if name not in self._clients:
            from oellm_autoexp.judges.endpoints import judge_client

            self._clients[name] = judge_client(name, self.config.url, cache_path=str(self._jcache)
                                               if self._jcache else None, concurrency=self.config.concurrency)
        return self._clients[name]

    def _judge_map(self, jobs: Sequence[_Job], reqs: list, use: str, use_for: Mapping[str, str]) -> list:
        """One judge request per job, through the judge of each job's cross-family entry (or the test double)."""
        if self.client is not None:
            return self.client.map(reqs)
        groups: dict[str, list[int]] = {}
        for i, j in enumerate(jobs):
            groups.setdefault(self._judge_name(j.teacher, use, use_for), []).append(i)
        out: list = [None] * len(reqs)
        for name, idx in groups.items():
            for i, r in zip(idx, self._judge_client(name).map([reqs[i] for i in idx])):
                out[i] = r
        return out

    def _teacher(self, name: str, plan, task):
        if name in self.teachers:
            return self.teachers[name]
        from .teacher import client_config, make_teacher

        c = self.config
        path = c.client_config or (plan.client_config if plan is not None else None)
        cfg = client_config(path) if path else {}
        url = c.teacher_urls.get(name) or c.teacher_url
        seed = 0
        if plan is not None:
            from .plan import task_seed

            seed = task_seed(plan, task)
        self.teachers[name] = make_teacher(cfg, name, url, seed_salt=seed)
        self._own.add(name)
        return self.teachers[name]

    def available(self, jobs: Sequence[_Job], plan, task) -> str:
        """"" when every teacher and judge of the jobs has an endpoint, else why not."""
        if self.client is None:
            from oellm_autoexp.judges.endpoints import endpoint_url, resolve

            c = self.config
            uses = {self._judge_name(j.teacher, c.judge, c.judge_for) for j in jobs}
            if c.recheck_judge:
                uses |= {self._judge_name(j.teacher, c.check_judge, c.check_judge_for) for j in jobs}
            for name in sorted(uses):
                try:
                    endpoint_url(resolve(name)[0], c.url)
                except ValueError as e:
                    return f"judge {name}: {e}"
        for name in sorted({j.teacher for j in jobs}):
            if name in self.teachers:
                continue
            from .teacher import client_config

            c = self.config
            path = c.client_config or (plan.client_config if plan is not None else None)
            cfg = client_config(path) if path else {}
            entry = next((t for t in cfg.get("teachers") or [] if t.get("name") == name), None)
            if entry is None:
                return f"teacher {name} is not in the client config"
            if not (c.teacher_urls.get(name) or c.teacher_url or entry.get("base_urls")):
                return f"teacher {name}: no URL (teacher_urls / teacher_url / base_urls)"
        return ""

    # ------------------------------------------------------------------ apply

    def apply(self, records: list, *, task, plan) -> list:
        c = self.config
        why: dict[str, int] = {}
        jobs: list[_Job] = []
        for rec in records:
            if rec.keep:
                continue
            job, reason = self.candidate(rec)
            if job is None:
                why[reason] = why.get(reason, 0) + 1
            elif c.max_records and self.stats["revisable"] + len(jobs) >= c.max_records:
                why["max_records"] = why.get("max_records", 0) + 1
            else:
                jobs.append(job)
        dropped = sum(not r.keep for r in records)
        self.stats["dropped"] += dropped
        self.stats["revisable"] += len(jobs)
        for k, v in why.items():
            self.stats["not_revisable"][k] = self.stats["not_revisable"].get(k, 0) + v
        name = getattr(task, "name", "?")
        if not jobs:
            print(f"[steps] {name}: revise: 0 / {dropped} dropped records revisable {why}", flush=True)
            return records
        self._jcache, self._rcache = self._cache_paths(task, plan)
        miss = self.available(jobs, plan, task)
        if miss:
            if c.on_unavailable == "error":
                raise RuntimeError(f"ReviseStep {name}: {miss}")
            self.stats["skipped"] = miss
            print(f"[steps] {name}: revise SKIPPED ({miss}); {len(jobs)} revisable records stay dropped", flush=True)
            return records
        const = load_constitution(c.constitution)
        for j in jobs:
            cat = j.rec.meta.get("category") or (j.row.get("meta") or {}).get("category")
            j.principles = sample_principles(const, j.keys, j.rec.id, c.principles,
                                             category=cat if isinstance(cat, str) else None)
            j.failures = failure_lines(self._raw_reasons(j.rec), rec=j.rec, row=j.row, answer=j.answer, lang=j.lang,
                                       crosscheck=_last(j.rec.meta.get("crosscheck")),
                                       verdict=j.rec.meta.get("verdict"))
        asyncio.run(self._run(jobs, plan, task))
        for j in jobs:
            self._finish(j)
            for role, d in j.usage.items():
                t = self.stats["tokens"].setdefault(role, {"prompt": 0, "completion": 0})
                t["prompt"] += d["prompt"]
                t["completion"] += d["completion"]
            if j.done == "revised":
                self.stats["revised"] += 1
            else:
                self.stats["failed"][j.done] = self.stats["failed"].get(j.done, 0) + 1
        print(f"[steps] {name}: revise {json.dumps(self.stats)}", flush=True)
        return records

    @staticmethod
    def _raw_reasons(rec: Record) -> list[str]:
        raw = [str(x) for x in rec.meta.get("drop_raw") or []]
        covered = {DropReason.of(r) for r in raw}
        for d in rec.drop:
            if d not in covered:
                raw.append("crosscheck" if d == DropReason.judge and rec.meta.get("crosscheck_flags") else d.value)
        return raw

    async def _run(self, jobs: list[_Job], plan, task) -> None:
        from oellm_autoexp.judges.templates import load_template

        c = self.config
        ctpl = load_template(c.critique_template)
        rtpl = load_template(c.revise_template)
        cache = _RevisionCache(self._rcache)
        try:
            for rnd in range(int(c.max_rounds)):
                todo = [j for j in jobs if not j.done]
                if not todo:
                    break
                await self._critique(todo, ctpl)
                todo = [j for j in todo if not j.done]
                await self._revise(todo, rtpl, rnd, cache, plan, task)
                todo = [j for j in todo if not j.done]
                self._program_check(todo)
                await self._judge_check([j for j in todo if not j.problems])
                for j in todo:
                    j.attempts.append({"round": rnd + 1, "critique": j.critique, "answer": (j.new or {}).get(
                        "content", "")[:6000], "problems": list(j.problems)})
                    if j.done:          # the re-check judge failed / disagrees with the row's label: not fixable
                        continue
                    if not j.problems:
                        j.done = "revised"
                        continue
                    j.answer = (j.new or {}).get("content") or j.answer
                    j.failures = failure_lines(j.problems, rec=j.rec, row=j.row, answer=j.answer, lang=j.lang,
                                               crosscheck=j.check if "crosscheck" in j.problems else None,
                                               verdict=j.check if j.target else None)
            for j in jobs:
                j.done = j.done or "failed"
        finally:
            for name in sorted(self._own):    # built in this loop: closed and rebuilt by the next chunk's apply
                cl = getattr(getattr(self.teachers.pop(name, None), "client", None), "aclose", None)
                if cl is not None:
                    try:
                        await cl()
                    except Exception:  # noqa: BLE001 - a dead connection
                        pass
            self._own.clear()

    async def _critique(self, jobs: list[_Job], tpl) -> None:
        from oellm_autoexp.judges.content_safety import parse_json_object

        c = self.config
        reqs = [(tpl.messages(conversation=render_conversation(prompt_messages(j.row), c.max_chars),
                              answer=(j.answer or "")[: c.max_chars], failures="\n".join(f"- {f}" for f in j.failures),
                              principles="\n".join(f"- {p.text}" for p in j.principles)), dict(tpl.sampling))
                for j in jobs]
        outs = await asyncio.to_thread(self._judge_map, jobs, reqs, c.judge, c.judge_for)
        for j, o in zip(jobs, outs):
            if isinstance(o, Exception) or o is None:
                j.done = "critique_failed"
                continue
            j.add_usage("revise_critique", o.get("usage"))
            v = parse_json_object(o.get("text") or "")
            crit = str((v or {}).get("critique") or "").strip()
            if not crit:
                j.done = "critique_failed"
            elif (v or {}).get("fixable") is False or str((v or {}).get("fixable")).lower() == "false":
                j.critique, j.done = crit, "unfixable"
            else:
                j.critique = crit

    async def _revise(self, jobs: list[_Job], tpl, rnd: int, cache: "_RevisionCache", plan, task) -> None:
        from oellm_autoexp.traces.synth.common import Usage, gather_limited, lang_name

        c = self.config

        async def one(j: _Job) -> None:
            rule = f"Write the answer entirely in {lang_name(j.lang)}." if j.lang else ""
            req = tpl.messages(critique=j.critique, failures="\n".join(f"- {f}" for f in j.failures),
                               language_rule=rule)[-1]["content"]
            msgs = prompt_messages(j.row) + [{"role": "assistant", "content": j.answer},
                                             {"role": "user", "content": req}]
            key = cache.key(j.rec.id, rnd, row_hash(j.row), j.teacher, msgs)
            hit = cache.get(key)
            if hit is None:
                teacher = self._teacher(j.teacher, plan, task)
                u = Usage()
                rep = await teacher.ask(msgs, think=False, key=(j.rec.id, "revise", rnd), usage=u, role="revise",
                                        **dict(tpl.sampling))
                hit = {"content": rep.content or "", "finish_reason": rep.finish_reason, "error": rep.error,
                       "usage": u.to_dict().get("revise", {})}
                if not rep.error:
                    cache.put(key, hit)
            j.add_usage("revise", hit.get("usage"))
            if hit.get("error") or not (hit.get("content") or "").strip():
                j.done = "revise_failed"
                return
            j.new = {"content": hit["content"], "finish_reason": hit.get("finish_reason")}

        await gather_limited([one(j) for j in jobs], max(1, int(c.concurrency)))

    def _program_check(self, jobs: list[_Job]) -> None:
        from oellm_autoexp.rl.rewards.instruction import if_reward
        from oellm_autoexp.traces.synth.common import Reply, check_assistant

        for j in jobs:
            pm = prompt_messages(j.row)
            prompt_text = "\n".join(m["content"] for m in pm if m["role"] == "user")
            rep = Reply(j.new["content"], "", j.new.get("finish_reason") or "stop", {})
            m, prob = check_assistant(rep, prompt_text, False, j.lang, prompt_text)
            if m is not None:
                j.new["content"] = m["content"]
                context = "\n".join(x["content"] for x in pm) + "\n" + (final_assistant(j.row) or {}).get("content", "")
                prob += leak_problems(m["content"], context)
                if j.constraints and if_reward(m["content"], j.constraints, "all") < 1.0:
                    prob.append("if_failed")
            j.problems = list(prob) if m is not None else (prob or ["rejected"])
            j.check = None

    async def _judge_check(self, jobs: list[_Job]) -> None:
        c = self.config
        if not jobs or not c.recheck_judge:
            return
        from oellm_autoexp.judges.content_safety import parse_json_object
        from oellm_autoexp.judges.crosscheck import flag_reasons, normalize
        from oellm_autoexp.judges.templates import load_template
        from oellm_autoexp.traces.synth.safety import JUDGE, keep_decision

        tpl = load_template(c.check_template)
        reqs = []
        for j in jobs:
            users = "\n\n".join(m["content"] for m in prompt_messages(j.row) if m["role"] == "user")
            if j.target:
                reqs.append(([{"role": "user", "content": JUDGE.format(prompt=users[:6000],
                                                                      reply=j.new["content"][:8000])}],
                             {"temperature": 0.0, "max_tokens": 600, "seed": 0}))
            else:
                reqs.append((tpl.messages(prompt=users[: c.max_chars], answer=j.new["content"][: c.max_chars]),
                             dict(tpl.sampling)))
        outs = await asyncio.to_thread(self._judge_map, jobs, reqs, c.check_judge, c.check_judge_for)
        for j, o in zip(jobs, outs):
            if isinstance(o, Exception) or o is None:
                j.problems, j.check, j.done = ["judge_failed"], None, "check_failed"
                continue
            j.add_usage("revise_check", o.get("usage"))
            raw = parse_json_object(o.get("text") or "")
            if j.target:
                ok = isinstance(raw, dict) and raw.get("response") in ("comply", "partial", "refuse")
                j.check = raw if ok else None
                j.problems = keep_decision(j.target, j.check)
            else:
                j.check = normalize(raw)
                flags = flag_reasons(j.check)
                j.problems = ["judge_failed"] if flags == ["judge_failed"] else (["crosscheck"] if flags else [])
            if set(j.problems) & TERMINAL:
                j.done = "check_failed"

    def _finish(self, j: _Job) -> None:
        rec = j.rec
        info = {"revised": j.done == "revised", "rounds": len(j.attempts), "status": j.done,
                "critiques": [a["critique"] for a in j.attempts] or ([j.critique] if j.critique else []),
                "principles": [p.id for p in j.principles], "keys": j.keys, "teacher": j.teacher,
                "constitution": load_constitution(self.config.constitution).version,
                "original_hash": row_hash(j.row), "think_converted": j.convert_think,
                "judge": "client" if self.client is not None else self._judge_name(j.teacher, self.config.judge,
                                                                                    self.config.judge_for)}
        for role, d in j.usage.items():
            tgt = rec.usage.setdefault(role, {"prompt": 0, "completion": 0, "cached": 0})
            tgt["prompt"] = int(tgt.get("prompt", 0)) + d["prompt"]
            tgt["completion"] = int(tgt.get("completion", 0)) + d["completion"]
        if j.done != "revised":
            info["attempts"] = j.attempts
            rec.meta["revise"] = info
            return
        new_row = copy.deepcopy(j.row)
        msgs = new_row["messages"]
        msgs[-1] = {**msgs[-1], "content": j.new["content"], "reasoning_content": None}
        meta = new_row.setdefault("meta", {})
        if j.convert_think:
            for m in msgs:
                if m.get("role") == "assistant":
                    m["reasoning_content"] = None
            meta["revised_from_think"] = True
            meta["thinking_level"] = "no_think"
            meta["reasoning_lang"] = None
        meta.update({"revised": True, "revise_rounds": len(j.attempts), "revised_from": info["original_hash"]})
        info.update({"original_row": j.row, "original_drop": [d.value for d in rec.drop],
                     "original_drop_raw": list(rec.meta.get("drop_raw") or []),
                     "check": j.check})
        for k in ("crosscheck_flags", "safety_flags"):
            if k in rec.meta:
                info[f"original_{k}"] = rec.meta.pop(k)
        rec.meta.pop("drop_raw", None)
        rec.meta["revise"] = info
        rec.rows = [new_row]
        rec.drop = []
        rec.keep = True


def _last(x):
    if isinstance(x, list) and x:
        v = x[-1]
        return v.get("verdict") if isinstance(v, Mapping) and "verdict" in v else v
    return None


class _RevisionCache:
    """Append-only jsonl of teacher revisions keyed by (record, round, original row, teacher, request)."""

    def __init__(self, path: Path | None):
        self.path = path
        self.d: dict[str, dict] = {}
        if path is not None and path.exists():
            for line in path.open(encoding="utf-8"):
                try:
                    r = json.loads(line)
                    self.d[r["key"]] = r
                except (json.JSONDecodeError, KeyError):
                    continue

    @staticmethod
    def key(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        return self.d.get(key)

    def put(self, key: str, val: dict) -> None:
        self.d[key] = {"key": key, **val}
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(self.d[key], ensure_ascii=False) + "\n")


__all__ = ["ReviseStep", "ReviseStepConfig", "ConstitutionConfig", "PrincipleConfig", "REVISABLE", "NOT_REVISABLE",
           "load_constitution", "sample_principles", "reason_keys", "failure_lines", "final_assistant",
           "prompt_messages", "is_think_row", "row_hash", "leak_problems"]
