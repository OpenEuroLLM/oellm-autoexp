"""Plans: the converted tranche-1 plan validates and produces the pre-unification argv; broken plans fail with a
readable message (synthgen_unification.md §8)."""

import importlib.util
import subprocess
import sys

import pytest
import yaml

from synthgen_helpers import ROOT

from oellm_autoexp.synthgen import plan as sp

TYPED = ROOT / "config/posttrain/synthgen/tranche1.yaml"
LEGACY = ROOT / "config/posttrain/traces/synthgen_tranche1.yaml"
CLI = ROOT / "scripts/posttrain/traces/synthgen.py"


def _synthgen_run():
    spec = importlib.util.spec_from_file_location("synthgen_run_t", ROOT / "scripts/posttrain/traces/synthgen_run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _base(**task):
    t = {"name": "t", "category": "nothink", "part": "A", "target": 5, "generator": {"class_name": "NothinkGenerator"}}
    t.update(task)
    return {"out_root": "/tmp/x", "tasks": [t]}


def test_typed_tranche1_validates():
    plan = sp.load_plan(TYPED)
    errors, warnings = sp.validate_plan(plan)
    assert errors == [] and warnings == []
    assert {t.part for t in plan.tasks} == {"A", "B", "C"} and len(plan.tasks) == 15


@pytest.mark.parametrize("part", ["A", "B", "C"])
def test_argv_identical_to_pre_unification(part):
    sr = _synthgen_run()
    legacy, ltasks = sr.load_plan(str(LEGACY), part)
    typed = sp.load_plan(TYPED)
    conc = sr.split_concurrency(ltasks, 384)
    tconc = sp.split_concurrency(sp.part_tasks(typed, part), typed.concurrency)
    assert conc == tconc
    for t in ltasks:
        tt = sp.task_by_name(typed, t["name"])
        want = sr.task_argv(legacy, t, "http://HEAD:8200", conc[t["name"]], 123, "ds41flash", 0)
        got = sp.task_argv(typed, tt, url="http://HEAD:8200", concurrency=tconc[t["name"]], remaining=123,
                           write_items=False)
        assert got == want, t["name"]
        assert sr.out_path(legacy, t) == sp.out_path(typed, tt)
        assert sp.runner_of(tt) == t["runner"]
    # the legacy file converted on the fly gives the same commands too
    conv = sp.load_plan(LEGACY)
    for t in sp.part_tasks(conv, part):
        assert sp.task_argv(conv, t, url="u", concurrency=4, remaining=1, write_items=False) == \
            sp.task_argv(typed, sp.task_by_name(typed, t.name), url="u", concurrency=4, remaining=1, write_items=False)


def test_synthgen_run_reads_typed_plans():
    sr = _synthgen_run()
    plan, tasks = sr.load_plan(str(TYPED), "B")
    assert [t["name"] for t in tasks] == ["tool_env", "tool_pi", "tool_fc"]
    assert sr.wrap(tasks[0], ["x"])[1] == "exec"                   # tool -> training image
    argv = sr.task_argv(plan, tasks[0], "http://H:1", 8, 3, "ignored", 0)
    assert argv[:4] == ["scripts/posttrain/traces/tool_traces.py", "run", "--gen", "env"]


def test_synthgen_lumi_tool_wrap_and_config_override(monkeypatch):
    sr = _synthgen_run()
    plan, tasks = sr.load_plan(str(TYPED), "B")
    tool = next(t for t in tasks if t["name"] == "tool_pi")
    assert sr.wrap(tool, ["x.py"], site="lumi") == [str(sr.pt.PY), "x.py"]
    monkeypatch.setenv("SYNTHGEN_SITE", "lumi")
    assert sr.wrap(tool, ["x.py"], site="any") == [str(sr.pt.PY), "x.py"]
    monkeypatch.delenv("SYNTHGEN_SITE")
    assert sr.wrap(tool, ["x.py"], site="any")[1] == "exec"
    assert sr.wrap(tool, ["x.py"], site="mn5")[1] == "exec"
    assert sr.wrap({"runner": "synth"}, ["y"], site="lumi") == [str(sr.pt.PY), "y"]
    with pytest.raises(SystemExit):
        sr.wrap({"runner": "synth_container"}, ["z"], site="lumi")
    monkeypatch.setenv("OELLM_TOOL_CONFIG", "config/posttrain/traces/tool_traces_v0_lumi.yaml")
    typed = sp.load_plan(TYPED)
    argv = sp.task_argv(typed, sp.task_by_name(typed, "tool_pi"), url="http://H:1/v1", concurrency=2,
                        remaining=1, write_items=False)
    assert argv[argv.index("--config") + 1] == "config/posttrain/traces/tool_traces_v0_lumi.yaml"


@pytest.mark.parametrize("mutate, msg", [
    (lambda d: d["tasks"][0].update(category="nope"), "unknown category"),
    (lambda d: d["tasks"][0].update(block="B99"), "unknown block"),
    (lambda d: d["tasks"][0].update(source="missing"), "unknown source"),
    (lambda d: d["tasks"][0].update(part=""), "part is empty"),
    (lambda d: d["tasks"][0].update(steps=[{"class_name": "VerifyStep", "verifiers": [{"type": "nope"}]}]),
     "unknown verifier type"),
    (lambda d: d["tasks"][0].update(steps=[{"class_name": "StatsStep"}]), "records steps"),
    (lambda d: d["tasks"][0].update(generator={"class_name": "ProblemsGenerator", "domain": "code"}),
     "synth_container"),
    (lambda d: d["tasks"][0].update(generator={"class_name": "NothinkGenerator", "teacher": "gpt9"}), "gpt9"),
    (lambda d: d["tasks"].append(dict(d["tasks"][0])), "duplicate task names"),
])
def test_invalid_plans_report(mutate, msg):
    d = _base()
    mutate(d)
    errors, _ = sp.validate_plan(sp.plan_from_dict(d))
    assert any(msg in e for e in errors), errors


@pytest.mark.parametrize("bad, msg", [
    ({"class_name": "NothinkGenerator", "augment_fraction": 0.3}, "augment_fraction"),
    ({"class_name": "NoSuchGenerator"}, "NoSuchGenerator"),
    ({"class_name": "MtifGenerator", "turns": "two"}, "turns"),
])
def test_strict_parse(bad, msg):
    with pytest.raises((ValueError, KeyError), match=msg):
        sp.plan_from_dict(_base(generator=bad))


def test_hash_rank_items_are_materialized(tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text("".join(f'{{"id": "i{k}", "prompt": "p{k}"}}\n' for k in range(30)))
    d = _base(source="s")
    d["out_root"] = str(tmp_path / "out")
    d["seed"] = 11
    d["sources"] = {"s": {"class_name": "JsonlSource", "paths": [str(items)], "n": 10}}
    plan = sp.plan_from_dict(d)
    t = plan.tasks[0]
    argv = sp.task_argv(plan, t, url="http://h:1", concurrency=4, remaining=10)
    assert "--shuffle" not in argv and argv[argv.index("--seed") + 1] == str(sp.task_seed(plan, t))
    path = argv[argv.index("--items") + 1]
    first = open(path).read()
    assert first.count("\n") == 10
    # file order does not matter
    lines = items.read_text().splitlines()
    items.write_text("\n".join(reversed(lines)) + "\n")
    sp.task_argv(plan, t, url="http://h:1", concurrency=4, remaining=10)
    assert open(path).read() == first


def test_cli_validate_plan_and_convert(tmp_path):
    r = subprocess.run([sys.executable, str(CLI), "validate", "--plan", str(TYPED)], cwd=ROOT, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    bad = tmp_path / "bad.yaml"
    d = yaml.safe_load(TYPED.read_text())
    d["tasks"][0]["category"] = "nope"
    bad.write_text(yaml.safe_dump(d))
    r = subprocess.run([sys.executable, str(CLI), "validate", "--plan", str(bad)], cwd=ROOT, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 1 and "unknown category 'nope'" in r.stdout
    r = subprocess.run([sys.executable, str(CLI), "plan", "--plan", str(TYPED), "--part", "A", "-o",
                        "_vars.v0=/elsewhere"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "--items /elsewhere/nothink.jsonl" in r.stdout
    r = subprocess.run([sys.executable, str(CLI), "convert", "--legacy", str(LEGACY)], cwd=ROOT, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0 and "NothinkGenerator" in r.stdout
