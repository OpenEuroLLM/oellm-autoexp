"""Distribution overview of the generated anneal mix (scripts/posttrain/traces/mix_overview.py;
docs/nucleus_hybrid_posttraining/mix_overview.md): planned volumes, token-weighted dimensions, the ledger table,
records mode, and the three outputs."""

import gzip
import json

import mix_overview as mo  # scripts/posttrain/traces (on sys.path via synthgen_helpers)
import yaml

from oellm_autoexp.synthgen import plan as sp

SPEC = {"kind": "nothink", "task": "howto", "task_desc": "asks for steps", "domain": "cooking",
        "topic": "baking bread", "persona": "a young chef who is in a hurry", "style": "a direct question",
        "length": "short"}


def _gz(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def setup(tmp_path):
    items = tmp_path / "items"
    _gz(items / "nothink_spec.jsonl.gz", [{"id": f"s{k}", "lang": "en", "spec": dict(SPEC, task=["howto", "email"][k % 2])}
                                         for k in range(10)])
    _gz(items / "bridge_spec.jsonl.gz", [{"id": f"b{k}", "lang": "de", "spec": dict(SPEC)} for k in range(4)])
    _gz(items / "levels_math.jsonl.gz", [{"id": f"m{k}", "prompt": "x", "source": ["numina15", "nemo_omr"][k % 2],
                                          "verifier": {"type": "math", "answer": "1"}} for k in range(6)])
    (items / "_manifest.json").write_text(json.dumps({"pools": {"nothink_spec": {"items": 1000},
                                                                "bridge_spec": {"items": 500},
                                                                "levels_math": {"items": 100},
                                                                "empty_pool": {"items": 0}}}))
    plan = {"seed": 1, "out_root": str(tmp_path / "gen"), "shards": 2,
            "sources": {k: {"class_name": "ShardedJsonlSource", "dir": f"/x/{k}"}
                        for k in ("nothink_spec", "bridge_spec", "levels_math", "empty_pool")},
            "tasks": [
                {"name": "nothink_spec", "category": "nothink", "part": "shards", "source": "nothink_spec",
                 "target": 400, "tags": ["spec"], "generator": {"class_name": "SpecGenerator", "mode": "nothink"}},
                {"name": "bridge_spec", "category": "multilingual", "part": "shards", "source": "bridge_spec",
                 "target": 9999, "generator": {"class_name": "SpecGenerator", "mode": "bridge"}},
                {"name": "levels", "category": "levels", "part": "shards", "source": "levels_math", "target": 50,
                 "generator": {"class_name": "LevelsGenerator"}},
                {"name": "bridge", "category": "multilingual", "part": "shards", "source": "empty_pool",
                 "target": 100, "generator": {"class_name": "BridgeGenerator"}}]}
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    (tmp_path / "items.yaml").write_text(yaml.safe_dump({"pools": {
        "nothink_spec": {"kind": "specs", "spec_kind": "nothink", "en_frac": 1.0},
        "bridge_spec": {"kind": "specs", "spec_kind": "bridge", "langs": ["de", "fr"], "en_frac": 0.0}}}))
    (tmp_path / "wave.yaml").write_text(yaml.safe_dump({"sweep": {"groups": [{"type": "list", "configs": [
        {"aux.group": "g1", "aux.tasks": "nothink_spec,bridge"}]}]}}))
    cfg = {"plan": str(tmp_path / "plan.yaml"), "wave": str(tmp_path / "wave.yaml"),
           "items_config": str(tmp_path / "items.yaml"), "manifest": str(items / "_manifest.json"),
           "items_dir": str(items), "tokenizer": "", "out_json": str(tmp_path / "o.json"),
           "out_md": str(tmp_path / "o.md"), "out_html": str(tmp_path / "o.html"),
           "teachers": {"DS": 1.0},
           "ledger": {"ch_sampled_B": 400, "nonview_early_B": 100, "nonview_late_B": 100,
                      "weights_early": {"B1_general": 0.5, "B6_multilingual": 0.5},
                      "weights_late": {"B1_general": 0.5, "B6_multilingual": 0.5},
                      "needed_unique_B": {"B1_general": 0.0002, "B6_multilingual": 0.01}},
           "tasks": {"nothink_spec": {"kept_per_attempt": 1000, "gen_per_kept": 1.0, "think": 0.0},
                     "bridge_spec": {"kept_per_attempt": 2000, "gen_per_kept": 2.0, "think": 1.0,
                                     "conditions": {"free": 0.8, "instr_en": 0.2}},
                     "levels": {"kept_per_attempt": 3000, "gen_per_kept": 5.0, "think": 0.75,
                                "trace_type": "reasoning_levels", "levels": {"medium": 0.5, "high": 0.5}},
                     "bridge": {"kept_per_attempt": 1000}},
           "blind_spots": [{"spot": "reply language", "block": "B6_multilingual", "tasks": ["bridge_spec"]},
                           {"spot": "abstention", "block": "B4_rc", "tasks": []}]}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def table(rep, dim, scope="plan"):
    return {k: s for k, _v, s in rep[scope]["tables"][dim]}


def test_plan_overview(tmp_path):
    cfg = mo.load_config(str(setup(tmp_path)))
    rep = mo.build(cfg, "cfg.yaml")
    by = {t["task"]: t for t in rep["base"]["tasks"]}
    assert by["nothink_spec"]["attempted"] == 400 and by["bridge_spec"]["attempted"] == 500     # min(target, pool)
    assert by["levels"]["attempted"] == 50 and by["bridge"]["attempted"] == 0                   # empty pool
    assert abs(by["nothink_spec"]["kept_B"] - 4e-4) < 1e-9 and abs(by["bridge_spec"]["generated_B"] - 2e-3) < 1e-9
    assert by["nothink_spec"]["wave1"] == "g1" and by["levels"]["wave1"] is None
    assert by["bridge_spec"]["lang"] == {"de": 0.5, "fr": 0.5} and by["nothink_spec"]["lang"] == {"en": 1.0}
    assert by["nothink_spec"]["facets"]["spec.task"] == {"howto": 0.5, "email": 0.5}
    assert by["nothink_spec"]["facets"]["spec.role"] is not None
    assert by["levels"]["facets"]["math.source"] == {"numina15": 0.5, "nemo_omr": 0.5}
    # token-weighted dimensions sum to 1
    for dim in ("block", "trace_type", "mode", "language", "language_group", "teacher"):
        assert abs(sum(table(rep, dim).values()) - 1.0) < 1e-3, dim
    tot = 0.0004 + 0.001 + 0.00015
    assert abs(table(rep, "mode")["think"] - (0.001 + 0.75 * 0.00015) / tot) < 1e-3
    assert set(table(rep, "thinking_level")) == {"medium (default)", "high"}
    assert rep["wave1"]["tasks"] == 2 and abs(rep["wave1"]["kept_B"] - 0.0004) < 1e-6
    led = {r["block"]: r for r in rep["ledger"]}
    assert led["B1_general"]["coverage"] == 2.0 and led["B6_multilingual"]["sampled_B"] == 100.0
    bs = {b["spot"]: b for b in rep["blind_spots"]}
    assert bs["abstention"]["state"] == "gap" and bs["reply language"]["state"] == "partly (later waves)"
    assert bs["reply language"]["not_in_wave1"] == ["bridge_spec"]
    assert rep["notes"]
    mo.write(rep, cfg)
    html = (tmp_path / "o.html").read_text()
    assert "<title>Anneal Mix Overview</title>" in html and "prefers-color-scheme: dark" in html
    assert "<script" not in html and "https://" not in html        # self-contained
    assert "| nothink_spec |" in (tmp_path / "o.md").read_text()
    assert json.loads((tmp_path / "o.json").read_text())["source"] == "plan"


def test_records_overview(tmp_path):
    cfgp = setup(tmp_path)
    root = tmp_path / "gen"
    rows = []
    for k in range(4):
        msgs = [{"role": "user", "content": "How do I bake bread?"},
                {"role": "assistant", "content": "Mix flour and water.", "reasoning_content": "think" if k % 2 else ""}]
        rows.append({"id": f"r{k}", "gen": "spec_nothink", "keep": k < 3, "drop": [] if k < 3 else ["lang"],
                     "rows": [{"id": f"r{k}#0", "messages": msgs, "language": "en", "meta": {}}],
                     "usage": {"teacher": {"prompt": 10, "completion": 20}},
                     "meta": {"spec": SPEC, "teacher": "ds41flash"}})
    f = root / "nothink_spec" / "shards" / "S00" / "spec_nothink.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (f.parent / "spec_nothink.dedup.jsonl").write_text(f.read_text())            # derived files are skipped
    cfg = mo.load_config(str(cfgp), ["source=records", f"records_root={root}"])
    rep = mo.build(cfg)
    by = {t["task"]: t for t in rep["base"]["tasks"]}
    t = by["nothink_spec"]
    assert t["attempted"] == 4 and t["kept"] == 3 and t["generated_B"] == 80 / 1e9
    assert t["teacher"] == {"ds41flash": 1.0} and t["facets"]["spec.task"] == {"howto": 1.0}
    assert 0 < t["think"] < 1 and t["structure"]["conversations"] == 3
    assert by["levels"]["kept_B"] == 0


def test_cool2t_overview_config_parses():
    cfg = mo.load_config(str(sp.REPO_ROOT / "config/posttrain/synthgen/mix_overview_cool2t.yaml"))
    plan = sp.load_plan(sp.REPO_ROOT / cfg.plan)
    missing = {t.name for t in plan.tasks} - set(cfg.tasks)
    assert not missing, f"tasks without a profile: {missing}"
    assert set(mo.wave_tasks(str(sp.REPO_ROOT / cfg.wave))) <= {t.name for t in plan.tasks}
