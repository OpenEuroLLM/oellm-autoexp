#!/usr/bin/env python3
"""Probe of the critique -> revise step and the preference pairs (docs/nucleus_hybrid_posttraining/revise_and_pairs.md
§6) on the records of the 12-17 spec probe (cool2t_items.md §8.1), against the DS TEST endpoint.

Stages (one run, resumable: the replay and the teacher / judge calls are cached under ``out``):

1. share    the 12-17 records' dropped items by reason key: which share is revisable (no-think rows, every reason in
            ``ReviseStepConfig.revisable``), from the drop reasons alone;
2. replay   the DROPPED items of the ``replay`` tasks are generated again with the current generators (same plan,
            items and request seeds), so the dropped records carry their rejected rows (the 12-17 records have none);
3. judge    ``CrossJudgeStep`` over the KEPT no-think rows of the ``crosscheck`` tasks (``crosscheck_step.match``):
            judge drops become revisable too;
4. revise   ``ReviseStep`` over every task's records (critique -> revision by the record's teacher -> re-check);
5. pairs    ``PairExportStep`` (revision / attempts pairs) -> ``<out>/_export/revise_probe/pairs/<task>.jsonl``;
6. report   ``<out>/report.{json,md}``: revisable share, revision pass rate, tokens per revision, examples.

Cross-family rule (judges.md §2): only the DS test endpoint is served locally, so the probe's judge is DeepSeek
judging DeepSeek data. The probe passes its JudgeClient to the steps directly (the steps' test-double hook), so the
production check stays as it is; ``same_family_probe: true`` must be set to run that way, and every probe record is
stamped ``meta.revise.same_family_probe``.

    python scripts/posttrain/traces/revise_probe.py --config config/posttrain/synthgen/revise_probe_api.yaml
Launch: config/experiments/korbi/posttrain/revise_probe_local.yaml (run_autoexp, bash backend, local).
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from compoconf import ConfigInterface, parse_config  # noqa: E402

from oellm_autoexp.synthgen.pairs import PairExportStepConfig  # noqa: E402
from oellm_autoexp.synthgen.revise import ReviseStepConfig  # noqa: E402
from oellm_autoexp.synthgen.steps import CrossJudgeStepConfig  # noqa: E402

THINK_BY_MODE = {"nothink": False, "if": False, "bridge": True}   # spec modes without a per-record meta.think


@dataclass(kw_only=True)
class ReviseProbeConfig(ConfigInterface):
    """``plan``: the 12-17 probe plan (generators, sources, teachers); ``src_out``: its records + items; ``out``: this
    probe's out_root. ``share_tasks``: tasks of the revisable-share count; ``replay``: tasks whose dropped items are
    generated again; ``crosscheck``: tasks whose kept no-think rows are cross-checked first; ``revise_tasks``: tasks
    the ReviseStep runs on. Judge: ``judge_url`` (+ ``judge_model``, ``judge_chat_template_kwargs``)."""

    plan: str = "config/posttrain/synthgen/cool2t_spec_probe_api.yaml"
    src_out: str = "output/cool2t_spec_probe"
    out: str = "output/revise_probe"
    share_tasks: list[str] = field(default_factory=list)
    replay: list[str] = field(default_factory=list)
    crosscheck: list[str] = field(default_factory=list)
    revise_tasks: list[str] = field(default_factory=list)
    judge_url: str = "http://10.6.0.30:8000/v1"
    judge_model: str | None = None
    judge_chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    same_family_probe: bool = False
    # the test endpoint's served model changes (12-18: -TF -> -1214): the probe writes <out>/client_config.yaml with
    # these client-config teachers pointed at the served model (/v1/models of judge_url); [] = the config as is
    served_model_teachers: list[str] = field(default_factory=list)
    concurrency: int = 8
    crosscheck_step: CrossJudgeStepConfig = field(default_factory=CrossJudgeStepConfig)
    revise: ReviseStepConfig = field(default_factory=ReviseStepConfig)
    pairs: PairExportStepConfig = field(default_factory=PairExportStepConfig)
    examples: int = 6


def load_config(path: str) -> ReviseProbeConfig:
    import yaml

    from oellm_autoexp.synthgen import plan as sp

    sp.ensure_registrations()
    return parse_config(ReviseProbeConfig, yaml.safe_load(Path(path).read_text()) or {})


def _plan(cfg: ReviseProbeConfig):
    from oellm_autoexp.synthgen import plan as sp

    out = Path(cfg.out)
    ov = [f"out_root={out}", f"_vars.items={out / 'items'}"]
    if cfg.served_model_teachers:
        ov.append(f"client_config={served_client_config(cfg, sp.read_plan_dict(cfg.plan, ov))}")
    data = sp.read_plan_dict(cfg.plan, ov)
    return sp.plan_from_dict(data)


def served_model(url: str) -> str:
    import urllib.request

    with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=60) as r:
        return json.loads(r.read())["data"][0]["id"]


def served_client_config(cfg: ReviseProbeConfig, plan_data: dict) -> str:
    """<out>/client_config.yaml: the plan's client config with ``served_model_teachers`` on the served model."""
    import yaml

    data = yaml.safe_load(Path(plan_data.get("client_config") or "config/posttrain/traces/synth_v0.yaml").read_text())
    model = served_model(cfg.judge_url)
    for t in data.get("teachers") or []:
        if t.get("name") in cfg.served_model_teachers:
            t["model"] = model
    dst = Path(cfg.out) / "client_config.yaml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"[revise_probe] client config -> {dst} ({cfg.served_model_teachers} on {model})", flush=True)
    return str(dst)


def _src_records(cfg: ReviseProbeConfig, plan, task) -> list:
    from oellm_autoexp.synthgen import plan as sp
    from oellm_autoexp.synthgen.record import read_records

    p = Path(cfg.src_out) / task.name / sp.out_path(plan, task).name
    return read_records(p)


def _think(rec, task) -> bool:
    t = rec.meta.get("think")
    if isinstance(t, bool):
        return t
    mode = getattr(task.generator, "mode", None)
    return THINK_BY_MODE.get(mode, False)


# --------------------------------------------------------------------------- stages


def stage_share(cfg, plan) -> dict:
    from oellm_autoexp.synthgen import plan as sp
    from oellm_autoexp.synthgen.revise import reason_keys

    revisable = set(cfg.revise.revisable)
    out: dict[str, Any] = {}
    tot = collections.Counter()
    for name in cfg.share_tasks:
        task = sp.task_by_name(plan, name)
        recs = _src_records(cfg, plan, task)
        dropped = [r for r in recs if not r.keep]
        keys = collections.Counter(k for r in dropped for k in reason_keys(r))
        rev_any = [r for r in dropped if reason_keys(r) and set(reason_keys(r)) <= revisable]
        rev = [r for r in rev_any if not _think(r, task)]
        out[name] = {"records": len(recs), "dropped": len(dropped), "revisable_nothink": len(rev),
                     "revisable_incl_think": len(rev_any), "reason_keys": dict(keys.most_common())}
        tot.update({"records": len(recs), "dropped": len(dropped), "revisable_nothink": len(rev),
                    "revisable_incl_think": len(rev_any)})
    out["_total"] = dict(tot)
    return out


def stage_replay(cfg, plan) -> dict:
    """Write the dropped items of each replay task to <out>/items/<file> and generate them again (resumable)."""
    from oellm_autoexp.synthgen import plan as sp
    from oellm_autoexp.traces.schema import read_jsonl, write_jsonl

    res = {}
    for name in cfg.replay:
        task = sp.task_by_name(plan, name)
        dropped = {r.item_id or r.id for r in _src_records(cfg, plan, task) if not r.keep}
        src = plan.sources[task.source]
        for p in src.paths:
            dst = Path(p)
            orig = Path(cfg.src_out) / "items" / dst.name
            rows = [r for r in read_jsonl(orig) if str(r["id"]) in dropped]
            dst.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(dst, rows)
        drop_endpoint_failures(sp.out_path(plan, task))
        recs = sp.run_task(plan, task, concurrency=cfg.concurrency)
        res[name] = {"dropped_items": len(dropped), "replayed_now": len(recs)}
        print(f"[revise_probe] replay {name}: {res[name]}", flush=True)
    return res


ENDPOINT_FAILURES = ("request_error", "exception", "error", "prompt_write_failed")


def drop_endpoint_failures(path: Path) -> int:
    """Remove records that failed because the (shared, flaky) test endpoint did not answer, so the resumable
    replay attempts them again (``run_task`` skips item ids already in the file)."""
    if not path.exists():
        return 0
    keep, n = [], 0
    for line in path.read_text().splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        raw = [str(x).split(":")[-1] if str(x).startswith("turn") else str(x).split(":")[0]
               for x in (d.get("drop") or [])]
        if any(x in ENDPOINT_FAILURES for x in raw):
            n += 1
            continue
        keep.append(line)
    path.write_text("".join(x + "\n" for x in keep))
    if n:
        print(f"[revise_probe] {path}: {n} endpoint-failure records removed (retried)", flush=True)
    return n


def task_records(cfg, plan, task) -> list:
    """The task's probe records: the replayed records of the dropped items + the 12-17 records of the others."""
    from oellm_autoexp.synthgen import plan as sp
    from oellm_autoexp.synthgen.record import read_records

    src = _src_records(cfg, plan, task)
    if task.name not in cfg.replay:
        return src
    new = read_records(sp.out_path(plan, task))
    seen = {r.item_id or r.id for r in new}
    return [r for r in src if (r.item_id or r.id) not in seen] + new


def judge_client(cfg):
    from oellm_autoexp.judges.client import JudgeClient

    return JudgeClient(cfg.judge_url, cfg.judge_model, cache_path=str(Path(cfg.out) / "judge_cache.jsonl"),
                       concurrency=cfg.concurrency, chat_template_kwargs=cfg.judge_chat_template_kwargs)


def check_family(cfg, recs) -> None:
    """The probe judge is the DS test endpoint: refuse to judge DS data unless same_family_probe is set."""
    from oellm_autoexp.judges.endpoints import family_of

    fams = {family_of(r.meta.get("teacher")) for r in recs} - {None}
    if "deepseek" in fams and not cfg.same_family_probe:
        raise SystemExit("revise_probe: the probe judge (DS test endpoint) would judge DeepSeek data; set "
                         "same_family_probe: true (probe only; judges.md §2 cross-family rule)")
    if "deepseek" in fams:
        print("[revise_probe] WARNING: same-family judging (DS judges DS data) -- PROBE ONLY, the production "
              "ReviseStep / CrossJudgeStep refuse this", flush=True)


def run(cfg: ReviseProbeConfig) -> dict:
    from oellm_autoexp.synthgen import plan as sp
    from oellm_autoexp.synthgen.pairs import PairExportStep
    from oellm_autoexp.synthgen.record import write_records
    from oellm_autoexp.synthgen.revise import ReviseStep
    from oellm_autoexp.synthgen.steps import CrossJudgeStep, ExportContext

    plan = _plan(cfg)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"config": {k: v for k, v in vars(cfg).items() if not isinstance(v, ConfigInterface)},
                              "share": stage_share(cfg, plan)}
    report["replay"] = stage_replay(cfg, plan)
    jc = judge_client(cfg)
    ctx = ExportContext(plan=plan, parts=[], name="revise_probe", state=out / "_state", chat_root=str(out))
    tasks = {}
    for name in cfg.revise_tasks:
        task = sp.task_by_name(plan, name)
        recs = task_records(cfg, plan, task)
        check_family(cfg, recs)
        t: dict[str, Any] = {"records": len(recs), "dropped_before": sum(not r.keep for r in recs)}
        if name in cfg.crosscheck:
            kept0 = sum(r.keep for r in recs)
            recs = CrossJudgeStep(cfg.crosscheck_step, client=jc).apply(recs, task=task, plan=plan)
            t["crosscheck"] = {"kept_before": kept0, "flagged": sum("crosscheck_flags" in r.meta for r in recs)}
        rcfg = cfg.revise
        if cfg.served_model_teachers and not rcfg.client_config:
            import dataclasses

            rcfg = dataclasses.replace(rcfg, client_config=plan.client_config)
        step = ReviseStep(rcfg, client=jc)
        recs = step.apply(recs, task=task, plan=plan)
        for r in recs:
            if "revise" in r.meta:
                r.meta["revise"]["same_family_probe"] = True
        t["revise"] = step.stats
        f = out / name / "probe_records.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        write_records(f, recs)
        ctx.records[name] = f
        PairExportStep(cfg.pairs, client=jc).run(ctx, task=task)
        t["pairs"] = ctx.report["tasks"][name]["pairs"]
        t["revise_summary"] = ctx.report["tasks"][name]["revise"]
        t["per_record"] = per_record(recs)
        t["examples"] = examples(recs, cfg.examples)
        tasks[name] = t
        print(f"[revise_probe] {name}: {json.dumps(t['revise'])}", flush=True)
    report["tasks"] = tasks
    report["total"] = totals(tasks)
    report["judge_stats"] = jc.stats
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    (out / "report.md").write_text(markdown(report))
    print((out / "report.md").read_text(), flush=True)
    return report


# --------------------------------------------------------------------------- report


def per_record(recs) -> list[dict]:
    out = []
    for r in recs:
        rv = r.meta.get("revise")
        if not rv:
            continue
        u = {k: r.usage.get(k, {}) for k in ("revise_critique", "revise", "revise_check")}
        out.append({"id": r.id, "keys": rv.get("keys"), "status": rv.get("status"), "rounds": rv.get("rounds"),
                    "tokens": {k: {"prompt": int(v.get("prompt", 0)), "completion": int(v.get("completion", 0))}
                               for k, v in u.items()}})
    return out


def _cut(s: str, n: int) -> str:
    s = s or ""
    return s if len(s) <= n else s[:n] + " [...]"


def examples(recs, k: int) -> list[dict]:
    from oellm_autoexp.synthgen.revise import final_assistant, prompt_messages

    out = []
    for r in recs:
        rv = r.meta.get("revise") or {}
        if not rv:
            continue
        orig = rv.get("original_row") or (r.rows[0] if r.rows else {})
        pm = prompt_messages(orig) if orig else []
        last = (rv.get("attempts") or [{}])[-1] if not rv.get("revised") else {}
        out.append({"id": r.id, "status": rv.get("status"), "keys": rv.get("keys"), "rounds": rv.get("rounds"),
                    "principles": rv.get("principles"),
                    "prompt": _cut(pm[-1]["content"] if pm else "", 400),
                    "original": _cut((final_assistant(orig) or {}).get("content", ""), 500),
                    "critique": (rv.get("critiques") or [""])[-1],
                    "revised": _cut((final_assistant(r.rows[0]) or {}).get("content", "") if rv.get("revised")
                                    else last.get("answer", ""), 500),
                    "problems": last.get("problems")})
    ok = [e for e in out if e["status"] == "revised"]
    bad = [e for e in out if e["status"] != "revised"]
    return ok[: max(1, k - 2)] + bad[:2]


def totals(tasks: dict) -> dict:
    att = sum(t["revise"]["revisable"] for t in tasks.values())
    rev = sum(t["revise"]["revised"] for t in tasks.values())
    status = collections.Counter()
    for t in tasks.values():
        status.update(t["revise"]["failed"])
    rows = [p for t in tasks.values() for p in t["per_record"]]
    tok = {}
    for role in ("revise_critique", "revise", "revise_check"):
        pr = [p["tokens"][role]["prompt"] for p in rows if p["tokens"][role]]
        co = [p["tokens"][role]["completion"] for p in rows if p["tokens"][role]]
        tok[role] = {"n": len(pr), "prompt_mean": round(statistics.mean(pr)) if pr else 0,
                     "completion_mean": round(statistics.mean(co)) if co else 0}
    rounds = collections.Counter(p["rounds"] for p in rows if p["status"] == "revised")
    return {"attempted": att, "revised": rev, "pass_rate": round(rev / att, 3) if att else None,
            "failed": dict(status), "rounds_of_revised": dict(rounds), "tokens_per_attempted_record": tok,
            "pairs": {s: sum(t["pairs"].get(s, 0) for t in tasks.values()) for s in ("revision", "attempts",
                                                                                      "teachers")}}


def markdown(rep: dict) -> str:
    sh = rep["share"]
    lines = ["# Revise probe", "", "## Revisable share of the 12-17 dropped records", "",
             "| task | records | dropped | revisable (no-think) | revisable incl. think | reason keys |",
             "|---|---:|---:|---:|---:|---|"]
    for k, v in sh.items():
        if k == "_total":
            continue
        lines.append(f"| {k} | {v['records']} | {v['dropped']} | {v['revisable_nothink']} | "
                     f"{v['revisable_incl_think']} | {v['reason_keys']} |")
    t = sh["_total"]
    lines.append(f"| **total** | {t.get('records', 0)} | {t.get('dropped', 0)} | {t.get('revisable_nothink', 0)} | "
                 f"{t.get('revisable_incl_think', 0)} | |")
    lines += ["", "## Revision", "", "| task | records | dropped before | cross-check flagged | revisable | revised | "
              "not revisable | failed | pairs |", "|---|---:|---:|---:|---:|---:|---|---|---|"]
    for k, v in rep["tasks"].items():
        rv = v["revise"]
        lines.append(f"| {k} | {v['records']} | {v['dropped_before']} | {(v.get('crosscheck') or {}).get('flagged', '-')} "
                     f"| {rv['revisable']} | {rv['revised']} | {rv['not_revisable']} | {rv['failed']} | "
                     f"{ {s: v['pairs'].get(s) for s in ('revision', 'attempts')} } |")
    tt = rep["total"]
    lines += ["", f"Total: {tt['revised']} / {tt['attempted']} revised (pass rate {tt['pass_rate']}), failed "
              f"{tt['failed']}, rounds of the revised {tt['rounds_of_revised']}, pairs {tt['pairs']}.", "",
              "Tokens per attempted record (mean over records that made the call):", "",
              "| role | records | prompt | completion |", "|---|---:|---:|---:|"]
    for role, v in tt["tokens_per_attempted_record"].items():
        lines.append(f"| {role} | {v['n']} | {v['prompt_mean']} | {v['completion_mean']} |")
    lines += ["", "## Examples", ""]
    for k, v in rep["tasks"].items():
        for e in v["examples"]:
            lines += [f"### {k} / {e['id']} ({e['status']}, {e['keys']}, rounds {e['rounds']})", "",
                      f"- prompt: {e['prompt']!r}", f"- original: {e['original']!r}", f"- critique: {e['critique']!r}",
                      f"- revised: {e['revised']!r}"] + ([f"- problems: {e['problems']}"] if e.get("problems") else []) \
                + [""]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    run(load_config(a.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
