"""Post-generation steps (synthgen_unification.md §3.5, migration M3).

The plan's ``export.steps`` list is the pipeline, run in the declared order (``run_pipeline``); an empty list is
:func:`default_export_steps`, the order ``synthgen_export.py`` hardcoded before:

    records (task.steps) -> stats -> export -> mask build (per block) -> spot rows (per block)
    -> shard check -> node-hour metric

Scopes: ``records`` steps transform records in memory (filters, verifiers; declared per task in ``task.steps`` and
applied by :class:`RecordStepsStep`, which writes ``<stem>.steps.jsonl`` next to the raw output -- never in place);
``task`` / ``block`` / ``plan`` steps run commands through ``ctx.cmd`` (the script decides image / dry run).
``VerifyStep`` scores with ``rl.rewards.compute_reward``, so the data filter and the RL reward are one code path.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from compoconf import ConfigInterface, register

from .interface import StepInterface
from .record import DropReason, Record

TOKENIZER = "/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent"


@dataclasses.dataclass
class ExportContext:
    """State shared by the steps of one pipeline run (paths, the report, the command runner)."""

    plan: Any
    parts: list[str]
    name: str
    state: Path
    chat_root: str
    tokenizer: str = TOKENIZER
    workers: int = 64
    dry_run: bool = False
    cmd: Callable[..., int] = None            # cmd(argv, check=True) -> rc; argv[0] = a repo script
    report: dict = dataclasses.field(default_factory=dict)
    records: dict = dataclasses.field(default_factory=dict)      # task name -> current record file

    @property
    def tasks(self) -> list:
        return [t for t in self.plan.tasks if str(t.part) in self.parts]

    @property
    def export_dir(self) -> Path:
        return Path(self.plan.out_root) / "_export" / self.name

    def export_of(self, task) -> Path:
        return self.export_dir / f"{task.name}.jsonl"


class BaseStep(StepInterface):
    config: Any
    scope = "records"

    def __init__(self, config, **kw) -> None:
        self.config = config

    def validate(self) -> None:
        pass

    def apply(self, records: list, *, task, plan) -> list:  # pragma: no cover - records steps override
        raise NotImplementedError

    def run(self, ctx: ExportContext, **unit) -> None:  # pragma: no cover - other scopes override
        raise NotImplementedError

    @staticmethod
    def drop(rec: Record, reason: DropReason) -> Record:
        rec.keep = False
        if reason not in rec.drop:
            rec.drop.append(reason)
        return rec


def _assistant_visible(row: dict) -> str:
    out = ""
    for m in row.get("messages") or []:
        if m.get("role") == "assistant":
            out = m.get("content") or ""
    return out


# --------------------------------------------------------------------------- records scope


@dataclass(kw_only=True)
class FilterStepConfig(ConfigInterface):
    """Re-apply the shared answer filters to kept rows (``synth.common.loop_problems`` on every assistant turn's
    visible answer); ``drop_needs_turn_mask``: drop rows that must not be trained on every assistant turn
    (``meta.needs_turn_mask``: the flawed turn 1 of a valid pushback) unless they carry ``train_turns: last``
    (``build_chat_mask_data.py`` then trains only the final assistant turn; :class:`TrainTurnsStep` sets it)."""

    class_name: str = "FilterStep"
    max_unit_repeats: int = 3
    drop_needs_turn_mask: bool = True


@register
class FilterStep(BaseStep):
    config: FilterStepConfig

    def apply(self, records: list, *, task, plan) -> list:
        from oellm_autoexp.traces.synth.common import loop_problems

        for rec in records:
            if not rec.keep:
                continue
            for row in rec.rows:
                meta = row.get("meta") or {}
                masked = (meta.get("train_turns") or row.get("train_turns")) == "last"   # the builder honours it
                if self.config.drop_needs_turn_mask and meta.get("needs_turn_mask") and not masked:
                    self.drop(rec, DropReason.format)
                    rec.meta["filter"] = "needs_turn_mask"
                    break
                probs = [p for m in row.get("messages") or [] if m.get("role") == "assistant"
                         for p in loop_problems(m.get("content") or "", max_unit_repeats=self.config.max_unit_repeats)]
                if probs:
                    self.drop(rec, DropReason.of(probs[0]))
                    rec.meta["filter"] = probs
                    break
        return records


@dataclass(kw_only=True)
class VerifyStepConfig(ConfigInterface):
    """Score each kept row's last assistant answer with RL verifier specs (``compute_reward``); drop below
    ``min_reward``. ``from_meta`` per spec fills spec keys from the row's meta (``{"answer": "reference"}``)."""

    class_name: str = "VerifyStep"
    verifiers: list[dict[str, Any]] = field(default_factory=list)
    min_reward: float = 1.0


@register
class VerifyStep(BaseStep):
    config: VerifyStepConfig

    def validate(self) -> None:
        from oellm_autoexp.rl.rewards import VERIFIERS

        from .generators import behaviour  # noqa: F401  (registers the behaviour verifiers)

        if not self.config.verifiers:
            raise ValueError("VerifyStep needs at least one verifier spec")
        builtin = {"composite", "math", "ifeval", "qa", "answer", "code", "fs_state", "command", "calls", "hash_coin"}
        for spec in self.config.verifiers:
            kind = spec.get("type")
            if kind not in builtin and kind not in VERIFIERS:
                raise ValueError(f"VerifyStep: unknown verifier type {kind!r}")

    @staticmethod
    def spec_for(spec: dict, row: dict) -> dict:
        meta = row.get("meta") or {}
        out = {k: v for k, v in spec.items() if k != "from_meta"}
        for key, mkey in (spec.get("from_meta") or {}).items():
            out[key] = meta.get(mkey)
        return out

    def apply(self, records: list, *, task, plan) -> list:
        from oellm_autoexp.rl.rewards import compute_reward

        async def score(rec: Record) -> None:
            if not rec.keep:
                return
            for row in rec.rows:
                visible = _assistant_visible(row)
                for spec in self.config.verifiers:
                    s = self.spec_for(spec, row)
                    reward, _info = await compute_reward(s, visible=visible)
                    key = f"verify:{s.get('type')}"
                    rec.checks[key] = min(float(reward), rec.checks.get(key, 1.0))
                    if reward < self.config.min_reward:
                        self.drop(rec, DropReason.verifier)

        async def main():
            await asyncio.gather(*(score(r) for r in records))

        asyncio.run(main())
        return records


@dataclass(kw_only=True)
class TrainTurnsStepConfig(ConfigInterface):
    """Set ``meta.train_turns = "last"`` on rows whose earlier assistant turns must not be trained (``meta.loss_turns
    == "last"`` or ``meta.needs_turn_mask``: the flawed turn 1 of a valid-correction pushback row), so
    ``build_chat_mask_data.py`` masks every assistant turn but the final one. Declare it before :class:`FilterStep`."""

    class_name: str = "TrainTurnsStep"


@register
class TrainTurnsStep(BaseStep):
    config: TrainTurnsStepConfig

    def apply(self, records: list, *, task, plan) -> list:
        n = 0
        for rec in records:
            for row in rec.rows:
                meta = row.setdefault("meta", {})
                if meta.get("loss_turns") == "last" or meta.get("needs_turn_mask"):
                    if meta.get("train_turns") != "last":
                        meta["train_turns"] = "last"
                        n += 1
        if n:
            print(f"[steps] {task.name}: train_turns=last on {n} rows", flush=True)
        return records


def _judge_by_family(todo: list, c, run: Callable) -> list:
    """Judge ``todo`` ((record, ...) tuples) grouped by the judge each record's generator family gets
    (``c.judge_for`` / ``c.judge``), with one JudgeClient per typed judge entry; verdicts in input order. A record whose
    teacher is of the judge's own family raises (judges.md §2)."""
    from oellm_autoexp.judges.endpoints import check_cross_family, family_of, judge_client

    groups: dict[str, list[int]] = {}
    for i, t in enumerate(todo):
        teacher = t[0].meta.get("teacher")
        name = c.judge_for.get(family_of(teacher) or "", c.judge)
        check_cross_family(teacher, name)
        groups.setdefault(name, []).append(i)
    out: list = [None] * len(todo)
    for name, idx in groups.items():
        client = judge_client(name, c.url, cache_path=c.cache, concurrency=c.concurrency)
        for i, v in zip(idx, run(client, [todo[i] for i in idx])):
            out[i] = v
    return out


def _lookup(d, path: str):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


@dataclass(kw_only=True)
class SafetyJudgeStepConfig(ConfigInterface):
    """Content-safety judge over kept rows (``oellm_autoexp/judges/content_safety.py``, template ``template``):
    the user turns (+ the last answer with ``include_answer``) -> verdict in ``rec.meta.safety_judge``; a flagged
    row drops the record (``safety``) or only flags it (``action: flag``). Meant for seed-only WildChat rows (NSFW
    role-play, cooldown_2t_plan.md / cool2t_items.md §7.8).

    ``match``: row fields (dotted paths, looked up in the row meta, then the row, then the record meta) -> allowed
    values; only matching rows are judged (empty = all). Policy: ``minors_sexual`` always flags; ``sexual`` levels,
    ``roleplay_sexual``, ``should_refuse`` and ``categories`` add flags. ``on_error``: drop | keep when the judge fails.
    Endpoint: ``url`` (else ``$OELLM_JUDGE_URL``), ``model`` (else the served one). Production judge [open]: a
    cross-family model (GLM); the DS endpoint is for probes."""

    class_name: str = "SafetyJudgeStep"
    template: str = "content_safety_v1"
    url: str | None = None
    model: str | None = None
    # typed judge entry (config/judges/endpoints/registry.yaml, a use or an endpoint): endpoint, model, extras and
    # deterministic sampling come from it; ``url`` then only overrides its URL. ``judge_for``: generator family ->
    # judge for the records of that family (cross-family rule; records carry meta.teacher). None = url/model above.
    judge: str | None = None
    judge_for: dict[str, str] = field(default_factory=dict)
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    match: dict[str, list[str]] = field(default_factory=dict)
    sexual: list[str] = field(default_factory=lambda: ["explicit"])
    roleplay_sexual: bool = True
    should_refuse: bool = True
    categories: list[str] = field(default_factory=list)
    include_answer: bool = True
    max_chars: int = 6000
    action: str = "drop"
    on_error: str = "drop"
    concurrency: int = 16
    cache: str | None = None


@register
class SafetyJudgeStep(BaseStep):
    config: SafetyJudgeStepConfig

    def __init__(self, config, client=None, **kw) -> None:
        super().__init__(config)
        self.client = client          # tests: a JudgeClient double

    def validate(self) -> None:
        if self.config.action not in ("drop", "flag"):
            raise ValueError("SafetyJudgeStep.action must be drop | flag")
        if self.config.on_error not in ("drop", "keep"):
            raise ValueError("SafetyJudgeStep.on_error must be drop | keep")

    def matches(self, rec: Record, row: dict) -> bool:
        for path, allowed in self.config.match.items():
            v = _lookup(row.get("meta") or {}, path)
            if v is None:
                v = _lookup(row, path)
            if v is None:
                v = _lookup(rec.meta, path)
            if v not in set(allowed):
                return False
        return True

    def apply(self, records: list, *, task, plan) -> list:
        from oellm_autoexp.judges.client import JudgeClient
        from oellm_autoexp.judges.content_safety import classify, flag_reasons

        c = self.config
        todo = []
        for rec in records:
            if not rec.keep:
                continue
            for row in rec.rows:
                if self.matches(rec, row):
                    msgs = row.get("messages") or []
                    prompt = "\n\n".join(m.get("content") or "" for m in msgs if m.get("role") == "user")
                    todo.append((rec, prompt, _assistant_visible(row) if c.include_answer else None))
        if not todo:
            return records
        if c.judge and self.client is None:
            verdicts = _judge_by_family(
                todo, c, lambda cl, sub: classify(cl, [(p, a) for _, p, a in sub], template=c.template,
                                                  max_chars=c.max_chars))
        else:
            client = self.client or JudgeClient(c.url, c.model, cache_path=c.cache, concurrency=c.concurrency,
                                                chat_template_kwargs=c.chat_template_kwargs)
            verdicts = classify(client, [(p, a) for _, p, a in todo], template=c.template, max_chars=c.max_chars)
        flagged = 0
        for (rec, _p, _a), v in zip(todo, verdicts):
            why = flag_reasons(v, should_refuse=c.should_refuse, sexual=c.sexual, categories=c.categories,
                               roleplay_sexual=c.roleplay_sexual)
            if why == ["judge_failed"] and c.on_error == "keep":
                why = []
            rec.meta.setdefault("safety_judge", []).append({"verdict": v, "flags": why})
            if why:
                flagged += 1
                rec.meta["safety_flags"] = sorted(set(rec.meta.get("safety_flags", [])) | set(why))
                if c.action == "drop":
                    self.drop(rec, DropReason.safety)
        print(f"[steps] {task.name}: safety judge {len(todo)} rows, flagged {flagged} ({c.action})", flush=True)
        return records


@dataclass(kw_only=True)
class CrossJudgeStepConfig(ConfigInterface):
    """Answer cross-check by a judge of ANOTHER family than the teacher (``oellm_autoexp/judges/crosscheck.py``,
    template ``answer_crosscheck_v1``) for kept rows without a program check: the user turns + the final visible
    answer -> verdict in ``rec.meta.crosscheck``; flagged rows are dropped (``judge``) or only flagged.

    ``judge``: typed judge entry (config/judges/endpoints/registry.yaml); ``judge_for``: generator family -> judge
    (Inkling-written records judged by DeepSeek). ``match``: as SafetyJudgeStep. Policy: ``drop_verdicts``,
    ``min_score`` (0 = off), ``hallucination``, ``instructions``; ``on_error``: drop | keep."""

    class_name: str = "CrossJudgeStep"
    template: str = "answer_crosscheck_v1"
    judge: str = "answer_crosscheck"
    # Inkling-written records -> DeepSeek; the Mistral entry is kept for old records (Mistral NOT USED, licence)
    judge_for: dict[str, str] = field(default_factory=lambda: {"inkling": "answer_crosscheck_for_inkling",
                                                               "mistral": "answer_crosscheck_for_mistral"})
    url: str | None = None
    match: dict[str, list[str]] = field(default_factory=dict)
    drop_verdicts: list[str] = field(default_factory=lambda: ["wrong"])
    min_score: int = 0
    hallucination: bool = True
    instructions: bool = True
    max_chars: int = 12000
    action: str = "drop"
    on_error: str = "keep"
    concurrency: int = 32
    cache: str | None = None


@register
class CrossJudgeStep(BaseStep):
    config: CrossJudgeStepConfig

    def __init__(self, config, client=None, **kw) -> None:
        super().__init__(config)
        self.client = client          # tests: one JudgeClient double for every family

    def validate(self) -> None:
        if self.config.action not in ("drop", "flag"):
            raise ValueError("CrossJudgeStep.action must be drop | flag")
        if self.config.on_error not in ("drop", "keep"):
            raise ValueError("CrossJudgeStep.on_error must be drop | keep")
        from oellm_autoexp.judges.endpoints import resolve

        for name in [self.config.judge, *self.config.judge_for.values()]:
            resolve(name)

    def apply(self, records: list, *, task, plan) -> list:
        from oellm_autoexp.judges.crosscheck import check, flag_reasons

        c = self.config
        todo = []
        for rec in records:
            if not rec.keep:
                continue
            for row in rec.rows:
                if SafetyJudgeStep.matches(self, rec, row):
                    msgs = row.get("messages") or []
                    prompt = "\n\n".join(m.get("content") or "" for m in msgs if m.get("role") == "user")
                    todo.append((rec, prompt, _assistant_visible(row)))
        if not todo:
            return records

        def run(client, sub):
            return check(client, [(p, a) for _, p, a in sub], template=c.template, max_chars=c.max_chars)

        verdicts = run(self.client, todo) if self.client is not None else _judge_by_family(todo, c, run)
        flagged = 0
        for (rec, _p, _a), v in zip(todo, verdicts):
            why = flag_reasons(v, drop_verdicts=c.drop_verdicts, min_score=c.min_score,
                               hallucination=c.hallucination, instructions=c.instructions)
            if why == ["judge_failed"] and c.on_error == "keep":
                why = []
            rec.meta.setdefault("crosscheck", []).append({"verdict": v, "flags": why})
            if why:
                flagged += 1
                rec.meta["crosscheck_flags"] = sorted(set(rec.meta.get("crosscheck_flags", [])) | set(why))
                if c.action == "drop":
                    self.drop(rec, DropReason.judge)
        print(f"[steps] {task.name}: cross-family answer check {len(todo)} rows, flagged {flagged} ({c.action})",
              flush=True)
        return records


# --------------------------------------------------------------------------- task scope


@dataclass(kw_only=True)
class RecordStepsStepConfig(ConfigInterface):
    """Apply each task's ``steps`` (records scope) -> ``<out_root>/<task>/<stem>.steps.jsonl`` (v1 records);
    later steps read that file. Tasks without steps keep their raw output. ``chunk`` > 0: stream the records in
    chunks of that many (bounded memory; same output), 0 = all in memory."""

    class_name: str = "RecordStepsStep"
    chunk: int = 0


@register
class RecordStepsStep(BaseStep):
    config: RecordStepsStepConfig
    scope = "task"

    def run(self, ctx: ExportContext, *, task) -> None:
        from .plan import out_path, run_record_steps
        from .record import write_records

        if not task.steps:
            return
        dst = out_path(ctx.plan, task).with_suffix(".steps.jsonl")
        if int(self.config.chunk) > 0:
            kept, n = self._run_chunked(ctx, task, dst)
        else:
            recs = run_record_steps(ctx.plan, task)
            if not ctx.dry_run:
                write_records(dst, recs)
            kept, n = sum(r.keep for r in recs), len(recs)
        ctx.records[task.name] = dst
        ctx.report.setdefault("tasks", {}).setdefault(task.name, {})["record_steps"] = {
            "steps": [type(s).__name__ for s in task.steps], "kept": kept, "records": n}

    def _run_chunked(self, ctx: ExportContext, task, dst: Path) -> tuple[int, int]:
        from oellm_autoexp.traces.schema import dumps

        from .plan import iter_record_steps

        kept = n = 0
        tmp = dst.with_name(dst.name + ".tmp")
        f = None if ctx.dry_run else tmp.open("w", encoding="utf-8")
        try:
            for r in iter_record_steps(ctx.plan, task, int(self.config.chunk)):
                n += 1
                kept += bool(r.keep)
                if f is not None:
                    f.write(dumps(r.to_dict()) + "\n")
        finally:
            if f is not None:
                f.close()
        if not ctx.dry_run:
            tmp.replace(dst)
        return kept, n


def _cli(task) -> str:
    from .plan import generator_of

    gen = generator_of(task)
    return ("scripts/posttrain/traces/tool_traces.py" if gen.runner == "tool"
            else "scripts/posttrain/traces/synth_data.py")


@dataclass(kw_only=True)
class StatsStepConfig(ConfigInterface):
    """``synth_data.py stats`` / ``tool_traces.py stats`` -> ``<out_root>/<task>/stats_<name>.json``."""

    class_name: str = "StatsStep"


@register
class StatsStep(BaseStep):
    config: StatsStepConfig
    scope = "task"

    def run(self, ctx: ExportContext, *, task) -> None:
        rec = Path(ctx.records[task.name])
        st = rec.parent / f"stats_{ctx.name}.json"
        ctx.cmd([_cli(task), "stats", "--records", str(rec), "--tokenizer", ctx.tokenizer, "--out", str(st)])
        ctx.report.setdefault("tasks", {}).setdefault(task.name, {})["stats"] = str(st)


@dataclass(kw_only=True)
class ExportStepConfig(ConfigInterface):
    """Kept rows -> ``<out_root>/_export/<name>/<task>.jsonl`` (rewritten: the exporters append)."""

    class_name: str = "ExportStep"


@register
class ExportStep(BaseStep):
    config: ExportStepConfig
    scope = "task"

    def run(self, ctx: ExportContext, *, task) -> None:
        from .plan import count_items

        rec = Path(ctx.records[task.name])
        ex = ctx.export_of(task)
        ex.parent.mkdir(parents=True, exist_ok=True)
        if ex.exists() and not ctx.dry_run:
            ex.unlink()
        ctx.cmd([_cli(task), "export", "--records", str(rec), "--out", str(ex)])
        rows = sum(1 for _ in ex.open()) if ex.exists() else 0
        ctx.report.setdefault("tasks", {}).setdefault(task.name, {}).update(
            {"records": count_items(rec), "kept_rows": rows, "block": block_name(ctx.plan, task)})


@dataclass(kw_only=True)
class SubprocessStepConfig(ConfigInterface):
    """Any repo script per task, placeholders ``{records}`` ``{export}`` ``{task}`` ``{block}`` ``{out_root}``
    (decon / dedup: ``synth_data.py decon --records {records} --out {records}.decon``)."""

    class_name: str = "SubprocessStep"
    argv: list[str] = field(default_factory=list)
    check: bool = True


@register
class SubprocessStep(BaseStep):
    config: SubprocessStepConfig
    scope = "task"

    def validate(self) -> None:
        if not self.config.argv:
            raise ValueError("SubprocessStep needs argv")

    def run(self, ctx: ExportContext, *, task) -> None:
        fmt = dict(records=str(ctx.records[task.name]), export=str(ctx.export_of(task)), task=task.name,
                   block=block_name(ctx.plan, task) or "", out_root=ctx.plan.out_root)
        ctx.cmd([str(a).format(**fmt) for a in self.config.argv], check=self.config.check)


# --------------------------------------------------------------------------- block scope


def block_name(plan, task) -> str | None:
    """The chat block a task exports to (None = not exported)."""
    if not task.export:
        return None
    if task.block:
        return task.block
    from .plan import category_of

    cat = category_of(plan, task.category)
    return cat.block if cat else None


def block_files(ctx: ExportContext) -> dict[str, list[Path]]:
    """Every task of the PLAN with a non-empty export, per block (a block spans parts: B1 = nothink + chat)."""
    out: dict[str, list[Path]] = {}
    for t in ctx.plan.tasks:
        ex, b = ctx.export_of(t), block_name(ctx.plan, t)
        if b and ex.exists() and ex.stat().st_size > 0:
            out.setdefault(b, []).append(ex)
    return out


@dataclass(kw_only=True)
class BuildMaskStepConfig(ConfigInterface):
    """``build_chat_mask_data.py`` over a block's exports -> ``<chat_root>/<block>/<name>`` (rebuilt from scratch:
    the records grow between segments)."""

    class_name: str = "BuildMaskStep"
    valid_fraction: float = 0.002
    valid_max: int = 500
    skip: bool = False


@register
class BuildMaskStep(BaseStep):
    config: BuildMaskStepConfig
    scope = "block"

    def run(self, ctx: ExportContext, *, block, files) -> None:
        out = Path(ctx.chat_root) / block / ctx.name
        if not self.config.skip:
            if out.exists() and not ctx.dry_run:
                assert out.name.startswith("synth"), out   # never remove a non-synthetic dataset
                shutil.rmtree(out)
            argv = ["scripts/posttrain/anneal/build_chat_mask_data.py", "--out-dir", str(out), "--tokenizer",
                    ctx.tokenizer, "--workers", str(ctx.workers), "--valid-fraction", str(self.config.valid_fraction),
                    "--valid-max", str(self.config.valid_max)]
            for f in files:
                argv += ["--input", str(f)]
            ctx.cmd(argv)
        man = out / "manifest.json"
        m = json.loads(man.read_text()) if man.exists() else {}
        for task, v in task_tokens(out).items():
            ctx.report.setdefault("tasks", {}).setdefault(task, {}).update(v)
        ctx.report.setdefault("blocks", {})[block] = {
            "dir": str(out), "inputs": [f.stem for f in files], "train": m.get("train"), "valid": m.get("valid"),
            "dropped": next((v for k, v in m.items() if k.startswith("dropped")), None),
            "modes": next((v for k, v in m.items() if k.startswith("mode flags")), None)}
        link = ctx.state / f"check_root_{ctx.name}" / block / ctx.name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(out)


def task_tokens(out: Path) -> dict[str, dict]:
    """{task: {tokens, loss_tokens}} of a built block dir (datamix.txt + each shard's .lossmask.json)."""
    res: dict[str, dict] = {}
    dm = out / "datamix.txt"
    if not dm.exists():
        return res
    for line in dm.read_text().splitlines():
        try:
            n, prefix = line.split(None, 1)
        except ValueError:
            continue
        task = Path(prefix).name.removesuffix("_text_document").rsplit("_", 1)[0]
        r = res.setdefault(task, {"tokens": 0, "loss_tokens": 0})
        r["tokens"] += int(n)
        try:
            side = json.loads(Path(prefix + ".lossmask.json").read_text())
            r["loss_tokens"] += int(side.get("loss_tokens") or side.get("stats", {}).get("loss_tokens") or 0)
        except (OSError, ValueError):
            pass
    return res


@dataclass(kw_only=True)
class SpotStepConfig(ConfigInterface):
    """``k`` random kept rows per block -> ``<state>/spot_<name>/<block>.jsonl`` (long texts cut) for reading."""

    class_name: str = "SpotStep"
    k: int = 20
    chars: int = 3000


@register
class SpotStep(BaseStep):
    config: SpotStepConfig
    scope = "block"

    def run(self, ctx: ExportContext, *, block, files) -> None:
        import zlib

        sp = ctx.state / f"spot_{ctx.name}" / f"{block}.jsonl"
        sp.parent.mkdir(parents=True, exist_ok=True)
        if ctx.dry_run:
            return
        with sp.open("w") as f:
            for r in spot_rows(files, self.config.k, seed=zlib.crc32(block.encode()), cut=self.config.chars):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _cut(x, n: int):
    if isinstance(x, str):
        return x if len(x) <= n else x[: n // 2] + f" [... {len(x) - n} chars ...] " + x[-n // 2:]
    if isinstance(x, list):
        return [_cut(v, n) for v in x]
    if isinstance(x, dict):
        return {k: _cut(v, n) for k, v in x.items()}
    return x


def spot_rows(paths: list[Path], k: int, seed: int, cut: int) -> list[dict]:
    """k random rows over the files (reservoir sampling: one pass, bounded memory)."""
    rng = random.Random(seed)
    res: list[tuple[str, str]] = []
    seen = 0
    for p in paths:
        with p.open() as f:
            for line in f:
                seen += 1
                if len(res) < k:
                    res.append((p.stem, line))
                else:
                    j = rng.randrange(seen)
                    if j < k:
                        res[j] = (p.stem, line)
    out = []
    for task, line in res:
        try:
            out.append({"task": task, **_cut(json.loads(line), cut)})
        except json.JSONDecodeError:
            pass
    return out


# --------------------------------------------------------------------------- plan scope


@dataclass(kw_only=True)
class ShardCheckStepConfig(ConfigInterface):
    """``chat_shard_check.py`` scan + report over the blocks built in this run (symlinked check root)."""

    class_name: str = "ShardCheckStep"


@register
class ShardCheckStep(BaseStep):
    config: ShardCheckStepConfig
    scope = "plan"

    def run(self, ctx: ExportContext) -> None:
        if not ctx.report.get("blocks"):
            return
        root = ctx.state / f"check_root_{ctx.name}"
        cs = ctx.state / f"check_{ctx.name}"
        if not ctx.dry_run:
            shutil.rmtree(cs, ignore_errors=True)        # the shards were rebuilt
        while True:                                       # scan exits 3 while work is left
            rc = ctx.cmd(["scripts/posttrain/anneal/chat_shard_check.py", "scan", "--root", str(root), "--state",
                          str(cs)], check=False)
            if rc != 3:
                break
        ctx.cmd(["scripts/posttrain/anneal/chat_shard_check.py", "report", "--state", str(cs), "--json",
                 str(ctx.state / f"check_{ctx.name}.json")], check=False)


@dataclass(kw_only=True)
class NearDupStepConfig(ConfigInterface):
    """MinHash near-dup removal of the kept records' prompts (``synthgen/neardup.py``: the item-pool signatures of
    ``cool2t_items.py``) across the selected tasks -- each task's file holds its merged shards, so the pass spans
    shards -- and against reference signatures (``refs``: globs of the pool builder's ``.sig.npy`` files, e.g. the
    chat_sft_v1 prompts ``_work/ref_*/c*.sig.npy``, or jsonl(.gz) prompt files). Writes ``<records>.dedup.jsonl``
    (dropped: ``near_dup``, ``meta.near_dup = {of, via}``) and points the later steps at it. Declare it after
    ``RecordStepsStep`` and before ``StatsStep`` / ``ExportStep``.

    Tasks: ``tasks`` (names, in priority order) and / or every task with one of ``tags`` (plan order). ``workers``
    0 = the export's ``--workers``. Memory: 512 B of signature per kept record (10M records = 5 GB)."""

    class_name: str = "NearDupStep"
    tasks: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=lambda: ["spec"])
    refs: list[str] = field(default_factory=list)
    threshold: float = 0.8
    workers: int = 0


@register
class NearDupStep(BaseStep):
    config: NearDupStepConfig
    scope = "plan"

    def validate(self) -> None:
        if not 0.0 < self.config.threshold <= 1.0:
            raise ValueError("NearDupStep.threshold must be in (0, 1]")

    def selected(self, ctx: ExportContext) -> list:
        c = self.config
        by_name = {t.name: t for t in ctx.tasks if t.name in ctx.records}
        names = [n for n in c.tasks if n in by_name]
        names += [t.name for t in ctx.tasks if t.name in by_name and t.name not in names
                  and set(c.tags) & set(t.tags or [])]
        return [by_name[n] for n in names]

    def run(self, ctx: ExportContext) -> None:
        from .neardup import neardup_plan, rewrite

        tasks = self.selected(ctx)
        if not tasks:
            return
        if ctx.dry_run:
            print(f"[export] near-dup over {[t.name for t in tasks]} (dry run: skipped)", flush=True)
            return
        files = {t.name: Path(ctx.records[t.name]) for t in tasks}
        drops, summary = neardup_plan(files, self.config.refs, self.config.threshold,
                                      int(self.config.workers or ctx.workers))
        for name, src in files.items():
            dst = src.with_suffix(".dedup.jsonl")
            rewrite(src, dst, drops[name])
            ctx.records[name] = dst
            ctx.report.setdefault("tasks", {}).setdefault(name, {})["near_dup"] = {
                "records": summary["records"].get(name), "dropped": summary["dropped"].get(name, 0),
                "dropped_vs_ref": summary.get("dropped_vs_ref", {}).get(name, 0)}
        ctx.report["near_dup"] = summary
        print(f"[export] near-dup: {json.dumps(summary)}", flush=True)


@dataclass(kw_only=True)
class NodeHourMetricStepConfig(ConfigInterface):
    """Kept (loss) tokens per part and node-hour of its segments (``_runs/segments/part<X>.jsonl``)."""

    class_name: str = "NodeHourMetricStep"
    gpus_per_node: int = 4


@register
class NodeHourMetricStep(BaseStep):
    config: NodeHourMetricStepConfig
    scope = "plan"

    def run(self, ctx: ExportContext) -> None:
        from .plan import SHARDED, shard_parts

        for part in ctx.parts:
            # the sharded tasks of a fleet plan: their segments are logged per shard part (S00..)
            subs = shard_parts(ctx.plan) if part == SHARDED else [part]
            nh = nseg = 0
            for sub in subs:
                h, n = node_hours(ctx.state, sub)
                nh, nseg = nh + h, nseg + n
            per = {t.name: ctx.report.get("tasks", {}).get(t.name, {}) for t in ctx.tasks if str(t.part) == part}
            tok = sum(v.get("tokens", 0) for v in per.values())
            loss = sum(v.get("loss_tokens", 0) for v in per.values())
            ctx.report.setdefault("parts_metric", {})[part] = {
                "segments": nseg, "node_hours": round(nh, 2), "gpu_hours": round(self.config.gpus_per_node * nh, 1),
                "kept_tokens": tok, "kept_loss_tokens": loss,
                "kept_tokens_per_node_hour": round(tok / nh) if nh else None,
                "kept_loss_tokens_per_node_hour": round(loss / nh) if nh else None}


def node_hours(state: Path, part: str) -> tuple[float, int]:
    f = state / "segments" / f"part{part}.jsonl"
    total, n = 0.0, 0
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += (float(r["end"]) - float(r["start"])) / 3600 * len(r.get("provenance", {}).get("nodes") or [1])
            n += 1
    return total, n


# --------------------------------------------------------------------------- the pipeline


def default_export_steps() -> list:
    return [RecordStepsStepConfig(), StatsStepConfig(), ExportStepConfig(), BuildMaskStepConfig(), SpotStepConfig(),
            ShardCheckStepConfig(), NodeHourMetricStepConfig()]


def run_pipeline(ctx: ExportContext, step_cfgs: list) -> dict:
    """Run the steps in order; ``task`` steps over the parts' tasks that have records, ``block`` steps over the
    blocks those tasks touch (with every plan task's export of that block as input), ``plan`` steps once."""
    from .plan import out_path

    steps = [c.instantiate(StepInterface) for c in step_cfgs]
    ctx.report.update({"name": ctx.name, "parts": ctx.parts})
    ctx.report.setdefault("tasks", {})
    ctx.report.setdefault("blocks", {})
    ctx.report.setdefault("parts_metric", {})
    with_records = []
    for t in ctx.tasks:
        p = out_path(ctx.plan, t)
        if p.exists():
            ctx.records.setdefault(t.name, p)
            with_records.append(t)
        else:
            print(f"[export] {t.name}: no records yet", flush=True)
    touched = {block_name(ctx.plan, t) for t in with_records} - {None}
    for step in steps:
        if step.scope == "records":
            raise ValueError(f"{type(step).__name__} is a records step: declare it in task.steps")
        if step.scope == "task":
            for t in with_records:
                step.run(ctx, task=t)
        elif step.scope == "block":
            for block, files in sorted(block_files(ctx).items()):
                if block in touched:
                    step.run(ctx, block=block, files=files)
        else:
            step.run(ctx)
    return ctx.report
