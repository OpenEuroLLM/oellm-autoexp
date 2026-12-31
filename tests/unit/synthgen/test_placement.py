"""placement.yaml (task x shard -> one site) and synthgen_run.py --site: the MN5 and LUMI fleets never run the same
task x part. CPU only."""

import importlib.util

import yaml

from synthgen_helpers import ROOT

from oellm_autoexp.synthgen import plan as sp


def _driver():
    spec = importlib.util.spec_from_file_location("synthgen_run_pl", ROOT / "scripts/posttrain/traces/synthgen_run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _plan_file(tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text("".join(f'{{"id": "i{k}", "prompt": "p{k}"}}\n' for k in range(40)))
    d = {"seed": 5, "out_root": str(tmp_path / "out"), "shards": 4,
         "sources": {"s": {"class_name": "JsonlSource", "paths": [str(items)]}},
         "tasks": [{"name": "nt", "category": "nothink", "part": "shards", "source": "s", "target": 20,
                    "generator": {"class_name": "NothinkGenerator"}},
                   {"name": "chat", "category": "general", "part": "shards", "target": 8,
                    "generator": {"class_name": "ChatGenerator"}}]}
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(sp.dump_plan(sp.plan_from_dict(d))))
    return path


def _placement(tmp_path, key):
    p = tmp_path / "placement.yaml"
    p.write_text(yaml.safe_dump({"plans": {key: {"default": "mn5",
                                                 "sites": {"lumi": {"nt": "all", "chat": ["S01"]}}}}}))
    return p


def test_task_site_and_apply(tmp_path):
    m = _driver()
    path = _plan_file(tmp_path)
    pl = _placement(tmp_path, "PLAN")
    _, tasks = m.load_plan(str(path), "S01")
    names = sorted(t["name"] for t in tasks)
    assert names == ["chat.S01", "nt.S01"]
    kept, skipped = m.apply_placement(tasks, "mn5", "PLAN", pl)
    assert kept == [] and sorted(skipped) == ["chat.S01@lumi", "nt.S01@lumi"]
    kept, skipped = m.apply_placement(tasks, "lumi", "PLAN", pl)
    assert sorted(t["name"] for t in kept) == names and skipped == []
    _, tasks2 = m.load_plan(str(path), "S02")      # chat owns only S01 on lumi -> S02 stays on mn5
    kept, skipped = m.apply_placement(tasks2, "mn5", "PLAN", pl)
    assert [t["name"] for t in kept] == ["chat.S02"] and skipped == ["nt.S02@lumi"]
    kept, _ = m.apply_placement(tasks2, "lumi", "PLAN", pl)
    assert [t["name"] for t in kept] == ["nt.S02"]
    assert m.apply_placement(tasks2, "any", "PLAN", pl) == (tasks2, [])
    assert m.apply_placement(tasks2, "mn5", "OTHER", pl) == (tasks2, [])       # no entry: no constraint
    assert m.apply_placement(tasks2, "mn5", "PLAN", tmp_path / "missing.yaml") == (tasks2, [])


def test_main_skips_tasks_placed_elsewhere(tmp_path, capsys, monkeypatch):
    m = _driver()
    path = _plan_file(tmp_path)
    monkeypatch.setattr(m, "PLACEMENT_FILE", str(_placement(tmp_path, "PLAN")))
    assert m.main(["--plan", str(path), "--part", "S01", "--placement-key", "PLAN", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "skipping" in out and "no task of part S01 is placed here" in out
    assert m.main(["--plan", str(path), "--part", "S01", "--placement-key", "PLAN", "--site", "lumi",
                   "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "# nt.S01: 0/" in out and "# chat.S01: 0/" in out


def test_repo_placement_file_parses():
    m = _driver()
    pl = m.placement_of(ROOT / m.PLACEMENT_FILE, "config/posttrain/synthgen/cool2t_v1.yaml")
    assert pl is not None
    default, sites = pl
    assert default == "mn5" and m.task_site("prob_math", "S00", default, sites) == "lumi"
    assert m.task_site("chat", "S00", default, sites) == "lumi"
    assert m.task_site("if_spec", "S17", default, sites) == "lumi"
    assert m.task_site("prob_code", "S00", default, sites) == "mn5"
    assert m.task_site("regen_nothink", "S00", default, sites) == "mn5"
    assert m.task_site("tool_pi", "S00", default, sites) == "lumi"
