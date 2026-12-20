"""Plan loading, validation, items, client commands and in-process runs (synthgen_unification.md §3.6, §4).

``synthgen_run.py`` keeps the pool placement guard, the yield and the segment loop; for a typed plan it takes the
task list, output paths, concurrency split and client commands from here. The pre-unification plan format
(``config/posttrain/traces/synthgen_tranche1.yaml``) is converted by :func:`plan_from_legacy` and produces the same
client argv (``test_synthgen_plan.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from compoconf import asdict, parse_config

from . import blocks, seeds
from .config import CategoryConfig, PlanConfig, TaskConfig, uses_unified_noise as _uses_unified_noise
from .generators import ArgvContext, BaseGenerator
from .interface import GeneratorInterface, ItemSourceInterface, StepInterface

REPO_ROOT = Path(__file__).resolve().parents[2]


def ensure_registrations() -> None:
    from . import pairs, revise, semdedup, sources, steps, usernoise  # noqa: F401
    from .generators import ensure_registrations as gens

    gens()


# --------------------------------------------------------------------------- loading


def is_typed(data: Mapping[str, Any]) -> bool:
    """A typed plan has ``sources`` or generator configs; the legacy one has ``items`` + ``runner``/``gen``."""
    tasks = data.get("tasks") or []
    return "sources" in data or any(isinstance(t, Mapping) and "generator" in t for t in tasks)


def plan_from_dict(data: Mapping[str, Any]) -> PlanConfig:
    """Parse a plan dict strictly (unknown option, wrong type or unregistered ``class_name`` -> error)."""
    ensure_registrations()
    data = {k: v for k, v in dict(data).items() if not str(k).startswith("_")}   # _vars: interpolation only
    plan = parse_config(PlanConfig, data)
    if plan.exclude_tags:
        drop = set(plan.exclude_tags)
        plan.tasks = [t for t in plan.tasks if not drop & set(t.tags)]
    return plan


_REF = None


def _resolve(node, root):
    """``${a.b.c}`` references inside strings, resolved against the plan dict (no OmegaConf needed: the MN5
    autoexp env does not have it). A whole-string reference keeps the referenced value's type."""
    import re

    global _REF
    _REF = _REF or re.compile(r"\$\{([A-Za-z0-9_.]+)\}")

    def lookup(path):
        cur = root
        for part in path.split("."):
            cur = cur[int(part)] if isinstance(cur, list) else cur[part]
        return _resolve(cur, root)

    if isinstance(node, dict):
        return {k: _resolve(v, root) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve(v, root) for v in node]
    if isinstance(node, str) and "${" in node:
        m = _REF.fullmatch(node)
        if m:
            return lookup(m.group(1))
        return _REF.sub(lambda mm: str(lookup(mm.group(1))), node)
    return node


def apply_overrides(data: dict, overrides: Iterable[str]) -> dict:
    """Dotlist overrides ``a.b=value`` / ``tasks.0.target=100`` (value parsed as YAML)."""
    import yaml

    for ov in overrides:
        key, _, val = ov.partition("=")
        if not _:
            raise ValueError(f"override {ov!r} is not key=value")
        parts = key.split(".")
        cur = data
        for part in parts[:-1]:
            cur = cur[int(part)] if isinstance(cur, list) else cur.setdefault(part, {})
        last = parts[-1]
        if isinstance(cur, list):
            cur[int(last)] = yaml.safe_load(val)
        else:
            cur[last] = yaml.safe_load(val)
    return data


def read_plan_dict(path: str | Path, overrides: Iterable[str] = ()) -> dict:
    """The plan file as a dict: YAML, dotlist ``overrides``, then ``${...}`` references resolved."""
    import yaml

    data = yaml.safe_load(Path(path).read_text()) or {}
    data = apply_overrides(data, overrides)
    return _resolve(data, data)


def load_plan(path: str | Path, overrides: Iterable[str] = ()) -> PlanConfig:
    """A typed plan or a legacy plan file -> :class:`PlanConfig`."""
    data = read_plan_dict(path, overrides)
    return plan_from_dict(data) if is_typed(data) else plan_from_legacy(data)


# gen name -> (generator class, category) of the pre-unification plan
LEGACY_SYNTH = {"levels": "levels", "nothink": "nothink", "bridge": "multilingual", "mtif": "if_multi_turn",
                "safety": "safety", "identity": "identity", "longctx": "long", "chat": "general", "regen": "regen",
                "problems": None}
LEGACY_TOOL = {"fc": "ToolFcGenerator", "env": "ToolEnvGenerator", "pi": "ToolPiGenerator"}
PROBLEM_CATEGORY = {"math": "math", "if": "if", "code": "code", "tool": "tool"}


def legacy_task_dict(t: Mapping[str, Any], items: Mapping[str, str]) -> tuple[dict, dict | None]:
    """One legacy task -> (typed task dict, source dict or None)."""
    from .generators.synth import ADAPTERS

    name, runner, gen = str(t["name"]), str(t.get("runner") or "synth"), str(t.get("gen") or "")
    kwargs = dict(t.get("kwargs") or {})
    if runner == "tool":
        generator = {"class_name": LEGACY_TOOL[gen]}
        category = "tool"
    else:
        if gen not in ADAPTERS:
            raise ValueError(f"task {name}: unknown synth generator {gen!r}")
        generator = {"class_name": ADAPTERS[gen].__name__, "runner": runner, **kwargs}
        category = LEGACY_SYNTH[gen] or PROBLEM_CATEGORY.get(str(kwargs.get("domain") or "math"), "math")
    it = t.get("items")
    source = {"class_name": "JsonlSource", "paths": [it.format(**items)], "selection": "client"} if it else None
    block = t.get("block")
    task = {"name": name, "category": category, "generator": generator, "source": f"{name}_items" if source else "",
            "target": int(t.get("target") or 0), "weight": float(t.get("weight", 1)), "part": str(t.get("part") or ""),
            "block": block, "export": block is not None}
    return task, source


def plan_from_legacy(d: Mapping[str, Any]) -> PlanConfig:
    """The pre-unification plan (``synthgen_tranche1.yaml``) as a :class:`PlanConfig`: items passed through to
    the client (``selection: client``), every task on ``seed`` (``derive_task_seeds: false``), so the argv stays
    identical. Keeps queued / running tranche plans working from their own snapshot."""
    items = d.get("items") or {}
    sources, tasks = {}, []
    for t in d.get("tasks") or []:
        task, src = legacy_task_dict(t, items)
        if src:
            sources[task["source"]] = src
        tasks.append(task)
    return plan_from_dict({"seed": int(d.get("seed") or 0), "derive_task_seeds": False,
                           "out_root": str(d.get("out_root") or ""), "concurrency": int(d.get("concurrency") or 384),
                           "sources": sources, "tasks": tasks, "export": {"name": "synth_ds41_t1"}})


def dump_plan(plan: PlanConfig) -> dict:
    return asdict(plan)


def plan_sha256(path: str | Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- lookups


def category_of(plan: PlanConfig, name: str) -> CategoryConfig | None:
    """The plan's category, else the registry's (as a CategoryConfig)."""
    if name in plan.categories:
        return plan.categories[name]
    c = blocks.CATEGORIES.get(name)
    if c is None:
        return None
    return CategoryConfig(block=c.block, share_of_ch=c.share_of_ch, target_tokens=c.target_tokens,
                          evals=list(c.evals))


def generator_of(task: TaskConfig) -> BaseGenerator:
    return task.generator.instantiate(GeneratorInterface)


def source(plan: PlanConfig, name: str) -> ItemSourceInterface:
    from .sources import CompositeSource

    cfg = plan.sources.get(name)
    if cfg is None:
        raise KeyError(f"unknown source {name!r}; known: {', '.join(sorted(plan.sources)) or '-'}")
    src = cfg.instantiate(ItemSourceInterface)
    if isinstance(src, CompositeSource):
        src.resolve = lambda n, _p=plan: source(_p, n)
    return src


def task_by_name(plan: PlanConfig, name: str) -> TaskConfig:
    """A task of the plan, or one shard of a sharded task (``<task>.<part>``, e.g. ``nothink.S07``)."""
    for t in plan.tasks:
        if t.name == name:
            return t
    base, _, part = name.rpartition(".")
    k = shard_index(plan, part) if base else None
    if k is not None:
        for t in plan.tasks:
            if t.name == base and is_sharded(t):
                return shard_task(plan, t, k)
    raise KeyError(f"no task {name!r}; tasks: {', '.join(t.name for t in plan.tasks)}")


def part_tasks(plan: PlanConfig, part: str) -> list[TaskConfig]:
    """The tasks a pool run of ``part`` serves: the tasks of that part, plus (a shard part) shard k of every
    sharded task."""
    out = [t for t in plan.tasks if str(t.part) == str(part)]
    k = shard_index(plan, part)
    if k is not None:
        out += [shard_task(plan, t, k) for t in plan.tasks if is_sharded(t)]
    return out


def _base_seed(plan: PlanConfig, task: TaskConfig) -> int:
    if task.seed is not None:
        return int(task.seed)
    name = task.shard_of or task.name
    return seeds.task_seed(plan.seed, name) if plan.derive_task_seeds else int(plan.seed)


def task_seed(plan: PlanConfig, task: TaskConfig) -> int:
    """The task seed. A shard of a task WITH a source keeps the task's seed (selection and request seeds are a
    function of the item, whichever server attempts it); a shard of a source-less task (the generator makes its
    items from the seed) gets ``derive(seed, "shard", k)`` so the shards differ."""
    base = _base_seed(plan, task)
    if task.shard_of and not task.source:
        return seeds.derive(base, "shard", int(task.shard))
    return base


def out_path(plan: PlanConfig, task: TaskConfig) -> Path:
    if task.shard_of:
        return (Path(plan.out_root) / task.shard_of / "shards" / str(task.part) /
                f"{generator_of(task).stem}.jsonl")
    return Path(plan.out_root) / task.name / f"{generator_of(task).stem}.jsonl"


def items_path(plan: PlanConfig, task: TaskConfig) -> Path:
    if task.shard_of:
        return Path(plan.out_root) / "_items" / f"{task.shard_of}.{task.part}.s{task_seed(plan, task)}.jsonl"
    return Path(plan.out_root) / "_items" / f"{task.name}.s{task_seed(plan, task)}.jsonl"


# --------------------------------------------------------------------------- shards (the generation fleet)

SHARDED = "shards"          # TaskConfig.part of a task split over the plan's shard parts


def is_sharded(task: TaskConfig) -> bool:
    return str(task.part) == SHARDED and not task.shard_of


def shard_parts(plan: PlanConfig) -> list[str]:
    return [plan.shard_part.format(k) for k in range(int(plan.shards))]


def shard_index(plan: PlanConfig, part: str) -> int | None:
    if int(plan.shards) <= 0:
        return None
    try:
        return shard_parts(plan).index(str(part))
    except ValueError:
        return None


# --------------------------------------------------------------------------- teacher mix (several teachers)


def mix_active(plan: PlanConfig) -> bool:
    return bool(plan.teacher_mix.fleet) and int(plan.shards) > 0


def _apportion(shares: Mapping[str, float], n: int) -> dict[str, int]:
    """``n`` slots over the teachers by share: largest remainder, ties in mapping order."""
    names = list(shares)
    tot = float(sum(shares.values()))
    raw = {t: n * float(shares[t]) / tot for t in names}
    cnt = {t: int(raw[t]) for t in names}
    for t in sorted(names, key=lambda t: (-(raw[t] - cnt[t]), names.index(t)))[: n - sum(cnt.values())]:
        cnt[t] += 1
    return cnt


def fleet_teachers(plan: PlanConfig) -> dict[str, str]:
    """Shard part -> the teacher its server runs (contiguous blocks by ``teacher_mix.fleet`` share); empty without
    a mix."""
    if not mix_active(plan):
        return {}
    cnt = _apportion(plan.teacher_mix.fleet, int(plan.shards))
    order = [t for t in plan.teacher_mix.fleet for _ in range(cnt[t])]
    return dict(zip(shard_parts(plan), order))


def teacher_shards(plan: PlanConfig, teacher: str) -> list[int]:
    return [k for k, t in enumerate(fleet_teachers(plan).values()) if t == teacher]


def item_shares(plan: PlanConfig, task_name: str) -> dict[str, float]:
    m = plan.teacher_mix
    return dict(m.tasks.get(task_name) or m.shares or m.fleet)


def item_teacher(plan: PlanConfig, task_name: str, item_id: str) -> str:
    """The teacher of one item of a sharded task: a hash of (task, item id) against the task's shares."""
    shares = {t: float(w) for t, w in item_shares(plan, task_name).items() if float(w) > 0}
    u = seeds.unit(0, f"teacher_mix:{task_name}", str(item_id)) * sum(shares.values())
    acc = 0.0
    for t, w in shares.items():
        acc += w
        if u < acc:
            return t
    return list(shares)[-1]


def dual_share(plan: PlanConfig, task_name: str) -> float:
    """The share of a sharded task's items that every fleet teacher generates (``teacher_mix.dual_share`` /
    ``dual_tasks``; 0 = off)."""
    m = plan.teacher_mix
    return float(m.dual_tasks.get(task_name, m.dual_share))


def is_dual(plan: PlanConfig, task_name: str, item_id: str) -> bool:
    """The item goes to every fleet teacher: a ``both`` task, or a hash of (task, item id) below the dual share."""
    if task_name in plan.teacher_mix.both:
        return True
    d = dual_share(plan, task_name)
    return d > 0 and seeds.unit(0, f"teacher_dual:{task_name}", str(item_id)) < d


def item_shards(plan: PlanConfig, task_name: str, item_id: str) -> list[int]:
    """The shard indices an item of a sharded task goes to: one (``seeds.item_shard``) without a mix; with a mix one
    of its teacher's shards, or one shard per fleet teacher for a task in ``teacher_mix.both`` and for the
    ``dual_share`` of the items (:func:`is_dual`)."""
    n = int(plan.shards)
    if not mix_active(plan):
        return [seeds.item_shard(str(item_id), n)]
    teachers = (list(plan.teacher_mix.fleet) if is_dual(plan, task_name, item_id)
                else [item_teacher(plan, task_name, item_id)])
    out = []
    for t in teachers:
        ks = teacher_shards(plan, t)
        out.append(ks[seeds.item_shard(str(item_id), len(ks))])
    return out


_NAMES: dict[str, list[str]] = {}


def _teacher_names(path: str) -> list[str]:
    if path not in _NAMES:
        from .teacher import teacher_names

        _NAMES[path] = teacher_names(path)
    return _NAMES[path]


def _gen_teacher_config(plan: PlanConfig, task: TaskConfig) -> str:
    """The file the task's teacher names refer to (tool generators: their teachers.yaml)."""
    return getattr(task.generator, "teachers", None) or task.generator.client_config or plan.client_config


def with_teacher(plan: PlanConfig, task: TaskConfig, teacher: str) -> TaskConfig:
    """The task with its generator switched to ``teacher`` (aux: ``<teacher>_nothink`` when the client config has it,
    else the teacher itself)."""
    import dataclasses

    if task.generator.teacher == teacher:
        return task
    names = _teacher_names(_gen_teacher_config(plan, task))
    aux = f"{teacher}_nothink" if f"{teacher}_nothink" in names else teacher
    gen = dataclasses.replace(task.generator, teacher=teacher, aux_teacher=aux)
    return dataclasses.replace(task, generator=gen)


def part_teacher(plan: PlanConfig, part: str) -> str | None:
    """The teacher a pool run of ``part`` must serve: the fleet teacher of a shard part (mix), else the one teacher
    all of the part's tasks name; None when the part has no task. Several teachers in one part -> ValueError."""
    ft = fleet_teachers(plan)
    if str(part) in ft:
        return ft[str(part)]
    names = {t.generator.teacher for t in part_tasks(plan, part)}
    if len(names) > 1:
        raise ValueError(f"part {part}: tasks name several teachers {sorted(names)} (one server per part)")
    return next(iter(names), None)


_SELECTION: dict[tuple, tuple] = {}


def _selection(plan: PlanConfig, task: TaskConfig) -> list[dict]:
    """The sharded task's full selection (base seed), cached per plan object and task (64 shards read it once)."""
    key = (id(plan), task.shard_of or task.name)
    hit = _SELECTION.get(key)
    if hit is not None and hit[0] is plan:
        return hit[1]
    items = source(plan, task.source).items(seed=_base_seed(plan, task), name=task.source)
    _SELECTION[key] = (plan, items)
    return items


def presharded(plan: PlanConfig, task: TaskConfig):
    """The task's source when it is pre-sharded with the plan's shard count (``ShardedJsonlSource``), else None."""
    if not task.source:
        return None
    src = source(plan, task.source)
    if not hasattr(src, "shard_items"):
        return None
    if int(src.config.shards) != int(plan.shards):
        raise ValueError(f"task {task.shard_of or task.name}: source {task.source} has {src.config.shards} shards, "
                         f"the plan {plan.shards}")
    return src


def shard_target(plan: PlanConfig, task: TaskConfig, k: int) -> int:
    """Attempted items of shard k: of the task's first ``target`` selected items, those in shard k (an exact
    partition); a pre-sharded source: the target apportioned over the shard counts; a source-less task:
    ``target`` split evenly."""
    n = int(plan.shards)
    if not task.source:
        if mix_active(plan):  # the task's target over its teachers (by share; ``both``: each teacher all of it)
            t = fleet_teachers(plan)[shard_parts(plan)[k]]
            if task.name in plan.teacher_mix.both:
                tgt = int(task.target)
            else:
                tgt = _apportion({x: w for x, w in item_shares(plan, task.name).items() if float(w) > 0},
                                 int(task.target)).get(t, 0)
            ks = teacher_shards(plan, t)
            j = ks.index(k)
            return tgt // len(ks) + (1 if j < tgt % len(ks) else 0)
        return int(task.target) // n + (1 if k < int(task.target) % n else 0)
    pre = presharded(plan, task)
    if pre is not None:
        return pre.shard_targets(int(task.target))[k]
    head = _selection(plan, task)[: int(task.target)]
    return sum(1 for it in head if k in item_shards(plan, task.name, str(it["id"])))


def shard_task(plan: PlanConfig, task: TaskConfig, k: int) -> TaskConfig:
    """Shard k of a sharded task: name ``<task>.<part>``, part = the shard part, its own target / outputs."""
    import dataclasses

    if not is_sharded(task):
        raise ValueError(f"task {task.name} is not sharded (part: {task.part})")
    part = shard_parts(plan)[k]
    out = dataclasses.replace(task, name=f"{task.name}.{part}", part=part, shard_of=task.name, shard=int(k),
                              shards=int(plan.shards), target=shard_target(plan, task, k))
    if mix_active(plan):
        out = with_teacher(plan, out, fleet_teachers(plan)[part])
    return out


def shard_status(plan: PlanConfig, task: TaskConfig) -> dict:
    """Per shard of a sharded task: target, attempted items, records, kept, segments (provenance lines)."""
    from .record import iter_records

    out = {}
    for k, part in enumerate(shard_parts(plan)):
        st = shard_task(plan, task, k)
        p = out_path(plan, st)
        ids, recs, kept = set(), 0, 0
        for r in iter_records(p):
            ids.add(r.item_id or r.id)
            recs += 1
            kept += bool(r.keep)
        prov = p.parent / "_provenance.jsonl"
        segs = sum(1 for _ in prov.open()) if prov.exists() else 0
        out[part] = {"target": st.target, "attempted": len(ids), "records": recs, "kept": kept, "segments": segs,
                     "complete": len(ids) >= st.target}
    return out


def merge_shards(plan: PlanConfig, task: TaskConfig, *, write: bool = True, force: bool = False) -> dict:
    """Concatenate the shard outputs of a sharded task into ``out_path(plan, task)`` (the file the export reads),
    record lines unchanged (v0 or v1; a truncated last line skipped), shard order. Re-runnable: the merged file is
    rebuilt from the shards (atomic rename) and ``_merged.json`` records the summary; a merged file that exists
    without that summary (written by something else) is refused unless ``force``."""
    import hashlib
    import os
    import time

    from .record import Record

    if not is_sharded(task):
        raise ValueError(f"task {task.name} is not sharded")
    dst = out_path(plan, task)
    summary_path = dst.parent / "_merged.json"
    if write and dst.exists() and not summary_path.exists() and not force:
        raise FileExistsError(f"{dst} exists and was not written by merge_shards (force=True to replace it)")
    status = shard_status(plan, task)
    owner: dict[str, str] = {}
    cross = 0
    lines: list[str] = []
    for k, part in enumerate(shard_parts(plan)):
        p = out_path(plan, shard_task(plan, task, k))
        if not p.exists():
            continue
        seen_here: set[str] = set()
        with p.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = Record.from_dict(json.loads(line))
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
                i = r.item_id or r.id
                if i not in seen_here:
                    seen_here.add(i)
                    if i in owner:
                        cross += 1
                    owner.setdefault(i, part)
                lines.append(line)
    tot = {k: sum(v[k] for v in status.values()) for k in ("target", "attempted", "records", "kept", "segments")}
    summary = {"task": task.name, "out": str(dst), "shards": len(status), "target": int(task.target), **tot,
               "missing": [p for p, v in status.items() if v["target"] > 0 and v["records"] == 0],
               "incomplete": [p for p, v in status.items() if not v["complete"]],
               "cross_shard_dup_ids": cross, "per_shard": status,
               "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if write:
        text = "".join(x + "\n" for x in lines)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
        tmp.write_text(text)
        os.replace(tmp, dst)
        summary["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        tmp = summary_path.with_name(summary_path.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(summary, indent=1))
        os.replace(tmp, summary_path)
    return summary


def split_concurrency(tasks: list[TaskConfig], total: int) -> dict[str, int]:
    """Concurrency per task by weight (min 4), as ``synthgen_run.split_concurrency``."""
    w = sum(float(t.weight) for t in tasks) or 1.0
    return {t.name: max(4, int(total * float(t.weight) / w)) for t in tasks}


def count_items(path: str | Path) -> int:
    """Attempted items in an append-only output: distinct ``item_id`` (v1) or ``id`` (v0)."""
    from .record import iter_records

    return len({r.item_id or r.id for r in iter_records(path)})


# --------------------------------------------------------------------------- validation


def validate_plan(plan: PlanConfig, mix_groups: str | Path | None = blocks.MIX_GROUPS, check_files: bool = False
                  ) -> tuple[list[str], list[str]]:
    """``(errors, warnings)`` of a plan; raises nothing, so the CLI prints them all."""
    errors: list[str] = []
    warnings: list[str] = []
    if not plan.out_root:
        errors.append("out_root is empty")
    if not plan.tasks:
        errors.append("no tasks")
    names = [t.name for t in plan.tasks]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        errors.append(f"duplicate task names: {dup}")

    for cname, cat in plan.categories.items():
        if cat.block not in blocks.BLOCKS:
            errors.append(f"category {cname}: unknown block {cat.block!r} (synthgen.blocks.BLOCKS)")
    cats = {t.category for t in plan.tasks}
    share = sum((category_of(plan, c).share_of_ch if category_of(plan, c) else 0.0) for c in cats)
    if share > 1.0 + 1e-9:
        errors.append(f"share_of_ch of the plan's categories sums to {share:.3f} > 1")
    errors += blocks.check_categories()

    used_blocks: set[str] = set()
    stems: dict[str, str] = {}
    for t in plan.tasks:
        where = f"task {t.name}"
        cat = category_of(plan, t.category) if t.category else None
        if not t.category:
            errors.append(f"{where}: no category")
        elif cat is None:
            errors.append(f"{where}: unknown category {t.category!r} (plan categories or synthgen.blocks.CATEGORIES)")
        b = t.block or (cat.block if cat else None)
        if t.export:
            if b is None:
                errors.append(f"{where}: no block (set block or a category with one, or export: false)")
            elif b not in blocks.BLOCKS:
                errors.append(f"{where}: unknown block {b!r}")
            else:
                used_blocks.add(b)
        if t.source and t.source not in plan.sources:
            errors.append(f"{where}: unknown source {t.source!r}")
        if t.target <= 0:
            errors.append(f"{where}: target must be > 0")
        if t.weight <= 0:
            errors.append(f"{where}: weight must be > 0")
        if not t.part:
            errors.append(f"{where}: part is empty")
        if t.shard_of or t.shard != -1 or t.shards:
            errors.append(f"{where}: shard_of / shard / shards are set by the shard expansion, not in a plan")
        if str(t.part) == SHARDED:
            if int(plan.shards) <= 0:
                errors.append(f"{where}: part 'shards' needs plan.shards > 0")
            if t.source and t.source in plan.sources:
                try:
                    if getattr(source(plan, t.source), "passthrough", None) is not None:
                        errors.append(f"{where}: a sharded task needs hash_rank selection (source {t.source} "
                                      "is selection: client)")
                    presharded(plan, t)
                except ValueError as e:
                    if "shards" in str(e):
                        errors.append(f"{where}: {e}")
                except Exception:  # noqa: BLE001 - reported with the source below
                    pass
        try:
            gen = generator_of(t)
            gen.validate()
            gen.validate_teachers(t.generator.client_config or plan.client_config)
            stems[t.name] = gen.stem
        except Exception as e:  # noqa: BLE001 - report, do not raise
            errors.append(f"{where}: generator: {e}")
        for k, step in enumerate(t.steps):
            try:
                s = step.instantiate(StepInterface)
                if s.scope != "records":
                    errors.append(f"{where}: step {k} {type(s).__name__} is a {s.scope} step (task.steps take "
                                  "records steps; pipeline steps go to export.steps)")
                s.validate()
            except Exception as e:  # noqa: BLE001
                errors.append(f"{where}: step {k}: {e}")
    if any(_uses_unified_noise(t) for t in plan.tasks):
        for t in plan.tasks:
            cl = {getattr(st, "class_name", type(st).__name__) for st in t.steps}
            has_gen = bool(getattr(t.user_noise, "enabled", False))
            has_exp = "NoiseStep" in cl
            if not (has_gen or has_exp) and "no_noise" not in (t.tags or []):
                warnings.append(f"task {t.name}: no typo-noise stage (add user_noise or NoiseStep, or tag no_noise)")
            if (has_gen or has_exp) and "NoiseVerifyStep" not in cl:
                warnings.append(f"task {t.name}: noised without NoiseVerifyStep (deterministic post-check)")
    errors += validate_teacher_mix(plan)
    if int(plan.shards) < 0:
        errors.append(f"shards must be >= 0, got {plan.shards}")
    elif int(plan.shards) > 0:
        try:
            sp_ = shard_parts(plan)
        except (IndexError, KeyError, ValueError) as e:
            sp_ = []
            errors.append(f"shard_part {plan.shard_part!r} does not format an index: {e}")
        if len(set(sp_)) != len(sp_):
            errors.append(f"shard_part {plan.shard_part!r} gives duplicate part names")
        clash = sorted(set(sp_) & {str(t.part) for t in plan.tasks})
        if clash:
            errors.append(f"shard parts {clash} are also explicit task parts")
        if not any(str(t.part) == SHARDED for t in plan.tasks):
            warnings.append(f"shards = {plan.shards} but no task has part: {SHARDED}")
    for k, step in enumerate(plan.export.steps):
        try:
            s = step.instantiate(StepInterface)
            if s.scope == "records":
                errors.append(f"export step {k} {type(s).__name__} is a records step (declare it in task.steps)")
            s.validate()
        except Exception as e:  # noqa: BLE001
            errors.append(f"export step {k}: {e}")

    for sname in plan.sources:
        try:
            src = source(plan, sname)
            src.validate()
            if check_files and hasattr(src, "files"):
                missing = [f for f in src.files() if not Path(f).exists()]
                if missing:
                    warnings.append(f"source {sname}: missing file(s) {missing}")
        except Exception as e:  # noqa: BLE001
            errors.append(f"source {sname}: {e}")

    if mix_groups:
        e, w = blocks.check_mix_groups(mix_groups, used=used_blocks)
        errors += e
        warnings += w
    return errors, warnings


# --------------------------------------------------------------------------- items and commands


def validate_teacher_mix(plan: PlanConfig) -> list[str]:
    """Errors of ``plan.teacher_mix`` (none without a mix)."""
    m = plan.teacher_mix
    if not (m.fleet or m.shares or m.tasks or m.both or m.dual_share or m.dual_tasks):
        return []
    errs: list[str] = []
    if not m.fleet:
        return ["teacher_mix: shares / tasks / both / dual_share need a fleet (teacher -> share of the shard parts)"]
    if int(plan.shards) <= 0:
        return ["teacher_mix needs plan.shards > 0 (one server per shard part)"]
    names = _teacher_names(plan.client_config)
    for t, w in m.fleet.items():
        if names and t not in names:
            errs.append(f"teacher_mix.fleet: {t!r} is not in {plan.client_config}")
        if float(w) <= 0:
            errs.append(f"teacher_mix.fleet: share of {t!r} must be > 0")
    cnt = _apportion(m.fleet, int(plan.shards)) if not errs else {}
    errs += [f"teacher_mix.fleet: {t!r} gets no shard part of {plan.shards}" for t, c in cnt.items() if c == 0]
    sharded = {t.name for t in plan.tasks if is_sharded(t)}
    for where, shares in [("shares", m.shares)] + [(f"tasks.{k}", v) for k, v in m.tasks.items()]:
        bad = sorted(set(shares) - set(m.fleet))
        if bad:
            errs.append(f"teacher_mix.{where}: {bad} not in the fleet (no server would serve them)")
        if shares and not any(float(w) > 0 for w in shares.values()):
            errs.append(f"teacher_mix.{where}: all shares are 0")
    for k in list(m.tasks) + list(m.both) + list(m.dual_tasks):
        if k not in sharded:
            errs.append(f"teacher_mix: task {k!r} is not a sharded task of the plan")
    for where, d in [("dual_share", m.dual_share)] + [(f"dual_tasks.{k}", v) for k, v in m.dual_tasks.items()]:
        if not 0.0 <= float(d) <= 1.0:
            errs.append(f"teacher_mix.{where}: {d} is not in [0, 1]")
    sourceless = {t.name for t in plan.tasks if is_sharded(t) and not t.source}
    for k in sorted(set(m.dual_tasks) & sourceless):
        if float(m.dual_tasks[k]) > 0:
            errs.append(f"teacher_mix.dual_tasks.{k}: a task without a source has no shared item ids (no pairs)")
    for t in plan.tasks:
        if is_sharded(t) and t.source and t.source in plan.sources:
            try:
                if presharded(plan, t) is not None:
                    errs.append(f"teacher_mix: task {t.name} reads a pre-sharded source; mix needs hash_rank selection")
            except ValueError:
                pass
    return errs


def select_task_items(plan: PlanConfig, task: TaskConfig) -> list[dict]:
    """The task's items in selection order (empty for a source-less task); a shard: the task's selection
    restricted to the items of that shard (same order)."""
    if not task.source:
        return []
    if task.shard_of:
        pre = presharded(plan, task)
        if pre is not None:
            return pre.shard_items(int(task.shard), seed=_base_seed(plan, task), name=task.source)
        return [it for it in _selection(plan, task)
                if int(task.shard) in item_shards(plan, task.shard_of, str(it["id"]))]
    return source(plan, task.source).items(seed=task_seed(plan, task), name=task.source)


def task_items(plan: PlanConfig, task: TaskConfig, write: bool = True) -> tuple[str | None, bool]:
    """``(item file for the client, client shuffles)``: a pass-through source hands its file over (the client
    shuffles); a hash-rank source is materialized to :func:`items_path` in selection order (no shuffle)."""
    if not task.source:
        return None, True
    src = source(plan, task.source)
    through = getattr(src, "passthrough", None)
    if through is not None:
        if task.shard_of:
            raise ValueError(f"task {task.name}: a sharded task needs hash_rank selection (not selection: client)")
        if len(through) != 1:
            raise ValueError(f"task {task.name}: a pass-through source must name exactly one file")
        return through[0], True
    path = items_path(plan, task)
    if write:
        from oellm_autoexp.traces.schema import write_jsonl

        write_jsonl(path, select_task_items(plan, task))
    return str(path), False


def task_argv(plan: PlanConfig, task: TaskConfig, *, url: str, concurrency: int, remaining: int,
              plan_path: str = "", write_items: bool = True) -> list[str]:
    """The client command of one task segment (no interpreter: the driver wraps it by ``runner``)."""
    items, shuffle = task_items(plan, task, write=write_items)
    ctx = ArgvContext(task=task, plan=plan, out=str(out_path(plan, task)), url=url, concurrency=int(concurrency),
                      remaining=int(remaining), seed=task_seed(plan, task), items=items, shuffle=shuffle,
                      plan_path=plan_path)
    return generator_of(task).client_argv(ctx)


def runner_of(task: TaskConfig) -> str:
    return generator_of(task).runner


# --------------------------------------------------------------------------- in-process runs


def run_task(plan: PlanConfig, task: TaskConfig, *, url: str | None = None, n: int | None = None,
             concurrency: int = 8, out: str | Path | None = None, client=None, aux_client=None,
             judge_url: str | None = None, judge_client=None) -> list[dict]:
    """Generate in-process (``synthgen.py run-task``): resumable (item ids already in ``out`` are skipped),
    records appended as they end. ``client`` / ``aux_client``: test doubles of the HTTP client."""
    import asyncio

    from oellm_autoexp.traces.schema import append_jsonl

    from .record import iter_records
    from .teacher import GenContext, client_config, make_teacher, noise_config

    gen = generator_of(task)
    ccfg = client_config(task.generator.client_config or plan.client_config)
    seed = task_seed(plan, task)
    teacher = make_teacher(ccfg, task.generator.teacher, url, seed_salt=seed, client=client)
    aux = make_teacher(ccfg, gen.aux_name, url, seed_salt=seed, client=aux_client or client)
    judge = None
    jname = gen.judge_name(task.generator.teacher)
    if jname:
        from oellm_autoexp.judges.endpoints import check_cross_family, endpoint_url, resolve

        check_cross_family(task.generator.teacher, jname)
        ep, _ = resolve(jname)
        judge = make_teacher(ccfg, ep.client_teacher, None if judge_client else endpoint_url(ep, judge_url),
                             seed_salt=seed, client=judge_client)
    out = Path(out or out_path(plan, task))
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = {r.item_id or r.id for r in iter_records(out)}
    items = select_task_items(plan, task)
    if task.budget.max_items:
        n = min(n or task.budget.max_items, task.budget.max_items)
    from oellm_autoexp.traces.client import TransportGuard

    from .teacher import stamp_teacher

    ctx = GenContext(teacher=teacher, aux=aux, seed=seed, task=task.name, source=task.source,
                     concurrency=int(concurrency), n=n, skip=skip,
                     on_record=TransportGuard(lambda r: append_jsonl(out, stamp_teacher(r, teacher.name, aux.name,
                                                                                       jname))),
                     noise={} if _uses_unified_noise(task) else noise_config(ccfg),
                     max_completion_tokens=task.budget.max_completion_tokens,
                     judge=judge, user_noise=task.user_noise if task.user_noise.enabled else None)
    return asyncio.run(gen.generate(items, ctx))


def run_record_steps(plan: PlanConfig, task: TaskConfig) -> list:
    """The task's records-scope steps, in order, over its records (v0 or v1) -> v1 records."""
    from .record import read_records

    records = read_records(out_path(plan, task))
    for cfg in task.steps:
        records = cfg.instantiate(StepInterface).apply(records, task=task, plan=plan)
    return records


def iter_record_steps(plan: PlanConfig, task: TaskConfig, chunk: int):
    """:func:`run_record_steps` in chunks of ``chunk`` records (bounded memory for 10^6-10^7-record tasks): every
    records-scope step works per record, so the result is the same; the step objects (judge clients, caches) are
    built once and reused over the chunks."""
    from .record import iter_records

    steps = [cfg.instantiate(StepInterface) for cfg in task.steps]
    buf: list = []

    def flush(recs):
        for st in steps:
            recs = st.apply(recs, task=task, plan=plan)
        return recs

    for r in iter_records(out_path(plan, task)):
        buf.append(r)
        if len(buf) >= int(chunk):
            yield from flush(buf)
            buf = []
    if buf:
        yield from flush(buf)


# --------------------------------------------------------------------------- coverage (§9.6: advisory)


def coverage(plan: PlanConfig, name: str = "synth", ch_tokens: int = 0) -> dict:
    """Per category: target vs kept tokens (stats_<name>.json ``tokens_total``, else the export report), and the
    category's realized share of ``ch_tokens`` (the chat group's token budget) vs ``share_of_ch``."""
    by_cat: dict[str, dict] = {}
    for t in plan.tasks:
        cat = category_of(plan, t.category)
        c = by_cat.setdefault(t.category, {"block": cat.block if cat else None,
                                           "share_of_ch": cat.share_of_ch if cat else 0.0,
                                           "target_tokens": cat.target_tokens if cat else 0, "tasks": {},
                                           "kept_tokens": 0})
        p = out_path(plan, t)
        st = p.parent / f"stats_{name}.json"
        tok = None
        if st.exists():
            try:
                tok = sum(int(v.get("tokens_total") or 0) for v in json.loads(st.read_text()).values()
                          if isinstance(v, dict))
            except (ValueError, AttributeError):
                tok = None
        c["tasks"][t.name] = {"target_items": t.target, "kept_tokens": tok}
        c["kept_tokens"] += tok or 0
    for c in by_cat.values():
        c["target_met"] = bool(c["target_tokens"]) and c["kept_tokens"] >= c["target_tokens"]
        c["share_realized"] = round(c["kept_tokens"] / ch_tokens, 5) if ch_tokens else None
    return by_cat


# --------------------------------------------------------------------------- replay (§4)


def replay(plan: PlanConfig, task: TaskConfig, n: int = 5, out: str | Path | None = None, client=None) -> dict:
    """Re-derive the first ``n`` items and their request seeds (fake teacher by default) and compare with the
    recorded ones (``meta.request_seeds`` of native generators). Returns {items, recorded, mismatches}."""
    import asyncio

    from .record import iter_records
    from .teacher import GenContext, client_config, make_teacher

    gen = generator_of(task)
    ccfg = client_config(task.generator.client_config or plan.client_config)
    seed = task_seed(plan, task)
    items = select_task_items(plan, task)[:n]
    got: list[dict] = []
    teacher = make_teacher(ccfg, task.generator.teacher, None, seed_salt=seed, client=client)
    aux = make_teacher(ccfg, gen.aux_name, None, seed_salt=seed, client=client)
    ctx = GenContext(teacher=teacher, aux=aux, seed=seed, task=task.name, source=task.source, concurrency=1, n=n,
                     on_record=got.append)
    asyncio.run(gen.generate(items, ctx))
    derived = {r["item_id"]: (r.get("meta") or {}).get("request_seeds") for r in got}
    recorded = {}
    for r in iter_records(out or out_path(plan, task)):
        if r.item_id in derived:
            recorded[r.item_id] = r.meta.get("request_seeds")
    # a request seed is a pure function of (task seed, item id, request key): the common prefix must agree (later
    # requests depend on the replies, which differ between the fake and the real teacher)
    mism = [i for i in recorded if recorded[i] is not None and derived[i] is not None and
            recorded[i][:min(len(recorded[i]), len(derived[i]))] != derived[i][:min(len(recorded[i]), len(derived[i]))]]
    return {"items": [str(it["id"]) for it in items], "derived": derived, "recorded": recorded, "mismatches": mism}


def resolved(plan: PlanConfig) -> dict:
    """The resolved plan with the per-task seeds (provenance, §4)."""
    d = dump_plan(plan)
    d["_task_seeds"] = {t.name: task_seed(plan, t) for t in plan.tasks}
    return d

