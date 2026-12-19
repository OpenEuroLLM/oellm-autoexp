#!/usr/bin/env python3
"""Typed synthetic-data plans (oellm_autoexp/synthgen; docs/nucleus_hybrid_posttraining/synthgen_unification.md).

    S="python scripts/posttrain/traces/synthgen.py"; P=config/posttrain/synthgen/tranche1.yaml
    $S validate --plan $P [--check-files]          # strict parse + cross-checks (blocks, mix groups, verifiers, ...)
    $S plan --plan $P --part A                     # dry run: per task done / target, runner, client argv
    $S run-task --plan P --task pushback --url http://HOST:PORT/v1 --n 50 --concurrency 16 --out X.jsonl
    $S steps --plan $P --task nothink              # the task's record steps -> <stem>.steps.jsonl
    $S coverage --plan $P [--ch-tokens N]          # categories: kept vs target tokens, realized share (advisory)
    $S replay --plan $P --task pushback --n 5      # re-derive the first n items + request seeds (fake teacher)
    $S summary --records out/pushback_probe/pushback.jsonl   # behaviour numbers (hold rate, ...)
    $S convert --legacy config/posttrain/traces/synthgen_tranche1.yaml   # print the typed plan of an old plan
    $S shards --plan $P [--task nothink]           # sharded tasks: per shard target / attempted / kept / segments
    $S merge --plan $P [--task nothink] [--dry-run] [--force]   # shard outputs -> <out_root>/<task>/<stem>.jsonl

The pool driver (placement guard, yield, segments) is synthgen_run.py; it reads typed plans too. The export
pipeline (stats -> export -> mask build -> spot -> shard check -> metric) is synthgen_export.py. Plans accept
dotlist overrides (``-o tasks.0.target=100``, ``-o _vars.v0=/path``).
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from oellm_autoexp.synthgen import plan as sp  # noqa: E402


def _load(a):
    return sp.load_plan(a.plan, a.override or [])


def cmd_validate(a) -> int:
    try:
        plan = _load(a)
    except Exception as e:  # noqa: BLE001 - the parse error is the message
        print(f"[synthgen] plan does not parse: {type(e).__name__}: {e}")
        return 1
    errors, warnings = sp.validate_plan(plan, a.mix_groups or None, check_files=a.check_files)
    for w in warnings:
        print(f"[synthgen] warning: {w}")
    for e in errors:
        print(f"[synthgen] error: {e}")
    seeds = {t.name: sp.task_seed(plan, t) for t in plan.tasks}
    print(json.dumps({"plan": a.plan, "tasks": len(plan.tasks), "parts": sorted({t.part for t in plan.tasks}),
                      "shards": plan.shards, "sharded_tasks": [t.name for t in plan.tasks if sp.is_sharded(t)],
                      "errors": len(errors), "warnings": len(warnings), "task_seeds": seeds}))
    return 1 if errors else 0


def cmd_plan(a) -> int:
    plan = _load(a)
    tasks = sp.part_tasks(plan, a.part) if a.part else plan.tasks
    conc = sp.split_concurrency(tasks, int(a.concurrency or plan.concurrency))
    for t in tasks:
        out = sp.out_path(plan, t)
        done = sp.count_items(out) if out.exists() else 0
        argv = sp.task_argv(plan, t, url=a.url, concurrency=conc[t.name], remaining=max(0, t.target - done),
                            plan_path=a.plan, write_items=a.write_items)
        print(f"# {t.name} [part {t.part}, {sp.runner_of(t)}, seed {sp.task_seed(plan, t)}]: {done}/{t.target} done")
        print(shlex.join(argv))
    return 0


def cmd_run_task(a) -> int:
    import time

    plan = _load(a)
    task = sp.task_by_name(plan, a.task)
    if a.seed is not None and a.seed != sp.task_seed(plan, task):
        task.seed = int(a.seed)
    t0 = time.time()
    url = a.url.removesuffix("/v1") + "/v1" if a.url else None
    recs = sp.run_task(plan, task, url=url, n=a.n, concurrency=a.concurrency, out=a.out,
                       judge_url=a.judge_url or None)
    kept = sum(bool(r.get("keep")) for r in recs)
    print(json.dumps({"task": task.name, "records": len(recs), "kept": kept, "seed": sp.task_seed(plan, task),
                      "wall_s": round(time.time() - t0), "out": str(a.out or sp.out_path(plan, task))}))
    return 0


def cmd_steps(a) -> int:
    from oellm_autoexp.synthgen.record import write_records

    plan = _load(a)
    task = sp.task_by_name(plan, a.task)
    recs = sp.run_record_steps(plan, task)
    dst = Path(a.out) if a.out else sp.out_path(plan, task).with_suffix(".steps.jsonl")
    write_records(dst, recs)
    drops: dict[str, int] = {}
    for r in recs:
        for d in r.drop:
            drops[d.value] = drops.get(d.value, 0) + 1
    print(json.dumps({"task": task.name, "records": len(recs), "kept": sum(r.keep for r in recs), "drops": drops,
                      "out": str(dst)}))
    return 0


def cmd_coverage(a) -> int:
    plan = _load(a)
    print(json.dumps(sp.coverage(plan, a.name, a.ch_tokens), indent=1))
    return 0


def cmd_replay(a) -> int:
    plan = _load(a)
    task = sp.task_by_name(plan, a.task)
    client = None
    if a.teacher == "fake":
        sys.path.insert(0, str(ROOT / "scripts/posttrain/traces"))
        import fake_teacher

        from oellm_autoexp.traces.client import OpenAIClient

        srv, url = fake_teacher.serve()
        client = OpenAIClient([url], "teacher", max_concurrency=4)
    res = sp.replay(plan, task, n=a.n, out=a.out, client=client)
    print(json.dumps(res, indent=1))
    return 1 if res["mismatches"] else 0


def cmd_summary(a) -> int:
    from oellm_autoexp.synthgen.generators.behaviour import summarize
    from oellm_autoexp.synthgen.record import iter_records

    recs = [r.to_dict() for p in a.records for r in iter_records(p)]
    refs = {}
    for p in a.items or []:
        from oellm_autoexp.synthgen.generators.behaviour import reference_of
        from oellm_autoexp.traces.schema import read_jsonl

        refs.update({str(it["id"]): reference_of(it) for it in read_jsonl(p)})
    if recs and all(r.get("gen") == "intent" for r in recs):     # the intent family (mt_noise_intent.md §3)
        from oellm_autoexp.synthgen.generators.intent import summarize as intent_summary

        res = intent_summary(recs)
    else:
        res = summarize(recs, refs)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


def _sharded(plan, names):
    tasks = [t for t in plan.tasks if sp.is_sharded(t) and (not names or t.name in names)]
    unknown = set(names or []) - {t.name for t in tasks}
    if unknown:
        raise SystemExit(f"not sharded tasks of the plan: {sorted(unknown)}")
    return tasks


def cmd_shards(a) -> int:
    plan = _load(a)
    out = {}
    for t in _sharded(plan, a.task):
        st = sp.shard_status(plan, t)
        tot = {k: sum(v[k] for v in st.values()) for k in ("target", "attempted", "records", "kept")}
        out[t.name] = {"target": t.target, **{f"sum_{k}": v for k, v in tot.items()},
                       "complete_shards": sum(v["complete"] for v in st.values()), "shards": len(st),
                       **({"per_shard": st} if a.per_shard else {})}
        print(f"# {t.name}: {tot['attempted']}/{tot['target']} attempted, {tot['kept']} kept, "
              f"{out[t.name]['complete_shards']}/{len(st)} shards complete")
    print(json.dumps(out, indent=1))
    return 0


def cmd_merge(a) -> int:
    plan = _load(a)
    res = {}
    for t in _sharded(plan, a.task):
        r = sp.merge_shards(plan, t, write=not a.dry_run, force=a.force)
        r.pop("per_shard", None)
        res[t.name] = r
        print(f"# {t.name}: {r['records']} records ({r['attempted']}/{r['target']} items) from {r['shards']} shards"
              f"{'' if a.dry_run else ' -> ' + r['out']}; missing {len(r['missing'])}, incomplete "
              f"{len(r['incomplete'])}, cross-shard duplicate ids {r['cross_shard_dup_ids']}")
    if a.summary_out:
        Path(a.summary_out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


def cmd_convert(a) -> int:
    import yaml

    plan = sp.plan_from_legacy(yaml.safe_load(Path(a.legacy).read_text()))
    print(yaml.safe_dump(sp.dump_plan(plan), sort_keys=False, width=120))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, task=False):
        p.add_argument("--plan", required=True)
        p.add_argument("-o", "--override", action="append", help="dotlist override of the plan (key.sub=yaml value)")
        if task:
            p.add_argument("--task", required=True)

    p = sub.add_parser("validate")
    common(p)
    p.add_argument("--mix-groups", default=str(ROOT / "config/posttrain/anneal_groups_v1.yaml"))
    p.add_argument("--check-files", action="store_true", help="warn about missing item files (run on MN5)")
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("plan")
    common(p)
    p.add_argument("--part", default=None)
    p.add_argument("--url", default="http://HEAD:8200")
    p.add_argument("--concurrency", type=int, default=0)
    p.add_argument("--write-items", action="store_true", help="materialize hash-rank item files")
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("run-task")
    common(p, task=True)
    p.add_argument("--url", default=None, help="teacher base URL (default: the client config's)")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--seed", type=int, default=None, help="must equal the plan's task seed unless overriding")
    p.add_argument("--out", default=None)
    p.add_argument("--judge-url", default=None, help="the generator's cross-family judge server (default: the judge "
                   "entry's url_env, e.g. $OELLM_JUDGE_URL_MISTRAL)")
    p.set_defaults(fn=cmd_run_task)

    p = sub.add_parser("steps")
    common(p, task=True)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_steps)

    p = sub.add_parser("coverage")
    common(p)
    p.add_argument("--name", default="synth_ds41_t1")
    p.add_argument("--ch-tokens", type=int, default=0, help="the chat group's token budget (realized shares)")
    p.set_defaults(fn=cmd_coverage)

    p = sub.add_parser("replay")
    common(p, task=True)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--teacher", default="fake", choices=["fake", "config"])
    p.add_argument("--out", default=None, help="the recorded output (default: the task's)")
    p.set_defaults(fn=cmd_replay)

    p = sub.add_parser("summary", help="behaviour probe numbers of pushback / premise records")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--items", nargs="*", default=[], help="item files (reference answers of older records)")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_summary)

    p = sub.add_parser("shards", help="status of the sharded tasks (per shard target / attempted / kept)")
    common(p)
    p.add_argument("--task", action="append", default=None)
    p.add_argument("--per-shard", action="store_true")
    p.set_defaults(fn=cmd_shards)

    p = sub.add_parser("merge", help="merge the shard outputs of sharded tasks (before the export)")
    common(p)
    p.add_argument("--task", action="append", default=None)
    p.add_argument("--dry-run", action="store_true", help="summary only, write nothing")
    p.add_argument("--force", action="store_true", help="replace a merged file not written by merge")
    p.add_argument("--summary-out", default=None)
    p.set_defaults(fn=cmd_merge)

    p = sub.add_parser("convert")
    p.add_argument("--legacy", required=True)
    p.set_defaults(fn=cmd_convert)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
