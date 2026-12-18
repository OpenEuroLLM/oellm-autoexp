"""Plan-level teacher mix (PlanConfig.teacher_mix, teacher_mistral5flash.md §6): fleet parts -> teachers, items ->
teacher by per-task shares, ``both`` tasks, the shard generator's teacher / aux, validation, the driver's teacher /
engine choice (synthgen_run.py), and that records carry their teacher. CPU, fake teacher."""

import argparse
import importlib.util
import json
import random

from synthgen_helpers import ROOT, behaviour_policy, math_items

from oellm_autoexp.synthgen import plan as sp

N = 8


def _items(path, n=400):
    rows = [{"id": f"it{k}", "prompt": f"p{k}"} for k in range(n)]
    random.Random(1).shuffle(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _plan(tmp_path, mix=None, target=300, **extra):
    d = {"seed": 5, "out_root": str(tmp_path / "out"), "shards": N,
         "sources": {"s": {"class_name": "JsonlSource", "paths": [str(_items(tmp_path / "items.jsonl"))]}},
         "tasks": [{"name": "nt", "category": "nothink", "part": "shards", "source": "s", "target": target,
                    "generator": {"class_name": "NothinkGenerator"}},
                   {"name": "both_t", "category": "nothink", "part": "shards", "source": "s", "target": 40,
                    "generator": {"class_name": "NothinkGenerator"}},
                   {"name": "chat", "category": "general", "part": "shards", "target": 100,
                    "generator": {"class_name": "ChatGenerator"}}],
         "teacher_mix": mix if mix is not None else
         {"fleet": {"ds41flash": 0.75, "mistral5flash": 0.25}, "tasks": {"nt": {"ds41flash": 0.5, "mistral5flash": 0.5}},
          "both": ["both_t"]}}
    d.update(extra)
    return sp.plan_from_dict(d)


def _shards(plan, name):
    return [next(t for t in sp.part_tasks(plan, p) if t.shard_of == name) for p in sp.shard_parts(plan)]


def test_no_mix_is_unchanged(tmp_path):
    plan = _plan(tmp_path, mix={})
    assert sp.validate_plan(plan, None)[0] == [] and sp.fleet_teachers(plan) == {}
    assert {t.generator.teacher for t in _shards(plan, "nt")} == {"ds41flash"}
    assert sp.part_teacher(plan, "S03") == "ds41flash"


def test_fleet_split_and_item_shares(tmp_path):
    plan = _plan(tmp_path)
    assert sp.validate_plan(plan, None)[0] == []
    ft = sp.fleet_teachers(plan)
    assert list(ft.values()) == ["ds41flash"] * 6 + ["mistral5flash"] * 2          # contiguous blocks, 0.75 / 0.25
    assert sp.part_teacher(plan, "S07") == "mistral5flash" and sp.part_teacher(plan, "S00") == "ds41flash"
    shards = _shards(plan, "nt")
    for t in shards:   # the shard's generator runs with its server's teacher (+ that teacher's aux)
        assert t.generator.teacher == ft[t.part] and sp.generator_of(t).aux_name == f"{ft[t.part]}_nothink"
    assert sum(t.target for t in shards) == 300
    got = {t.part: [it["id"] for it in sp.select_task_items(plan, t)] for t in shards}
    allids = [i for g in got.values() for i in g]
    assert len(allids) == len(set(allids)) == 400                                    # a partition
    head = {it["id"] for it in sp.select_task_items(plan, plan.tasks[0])[:300]}
    by_t = {"ds41flash": 0, "mistral5flash": 0}
    for t in shards:
        by_t[ft[t.part]] += t.target
        assert t.target == len(set(got[t.part]) & head)
        assert all(sp.item_teacher(plan, "nt", i) == ft[t.part] for i in got[t.part])
    assert 120 <= by_t["mistral5flash"] <= 180                                     # the task's 50 / 50, not the fleet's


def test_both_and_sourceless(tmp_path):
    plan = _plan(tmp_path)
    shards = _shards(plan, "both_t")
    ft = sp.fleet_teachers(plan)
    per = {"ds41flash": 0, "mistral5flash": 0}
    for t in shards:
        per[ft[t.part]] += t.target
    assert per == {"ds41flash": 40, "mistral5flash": 40}                          # every item by both teachers
    chat = _shards(plan, "chat")                                                   # source-less: by fleet share
    assert sum(t.target for t in chat if ft[t.part] == "mistral5flash") == 25
    assert sum(t.target for t in chat) == 100


def test_invalid_mixes(tmp_path):
    def errs(mix, **kw):
        return " ".join(sp.validate_plan(_plan(tmp_path, mix=mix, **kw), None)[0])

    assert "not in" in errs({"fleet": {"ds41flash": 1, "nosuch": 1}})
    assert "no shard part" in errs({"fleet": {"ds41flash": 0.99, "mistral5flash": 0.01}})
    assert "not in the fleet" in errs({"fleet": {"ds41flash": 1}, "shares": {"mistral5flash": 1}})
    assert "not a sharded task" in errs({"fleet": {"ds41flash": 1}, "both": ["nosuch"]})
    assert "need a fleet" in errs({"shares": {"ds41flash": 1}})


def test_driver_picks_teacher_and_engine(tmp_path):
    spec = importlib.util.spec_from_file_location("synthgen_run", ROOT / "scripts/posttrain/traces/synthgen_run.py")
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    plan = {"_typed": _plan(tmp_path)}

    def args(part, **kw):
        a = argparse.Namespace(part=part, teacher="", engine="auto", spec="auto", extra_args="auto")
        for k, v in kw.items():
            setattr(a, k, v)
        sr.resolve_teacher_args(a, plan)
        return a

    a = args("S07")
    assert (a.teacher, a.engine, a.spec, a.extra_args) == ("mistral5flash", "mistral", "mtp3", "")
    a = args("S00")   # DeepSeek keeps the old defaults exactly
    assert (a.teacher, a.engine, a.spec, a.extra_args) == ("ds41flash", "fork", "dspark5", sr.DS_EXTRA)
    a = args("S07", teacher="ds41flash", spec="")
    assert (a.teacher, a.engine, a.spec) == ("ds41flash", "fork", "")


def test_records_carry_their_teacher(tmp_path, fake_server):
    from synthgen_helpers import write_client_config

    _srv, url = fake_server(behaviour_policy())
    ccfg = write_client_config(tmp_path / "client.yaml", url)
    d = {"seed": 3, "out_root": str(tmp_path / "out"), "client_config": str(ccfg),
         "sources": {"m": {"class_name": "JsonlSource", "paths": [str(math_items(tmp_path / "m.jsonl", 4))]}},
         "tasks": [{"name": "pb", "category": "pushback", "part": "A", "source": "m", "target": 2,
                    "generator": {"class_name": "PushbackGenerator", "teacher": "fake", "aux_teacher": "fake_nothink",
                                  "invalid_ratio": 1.0, "samples": 2, "min_hold": 1}}]}
    plan = sp.plan_from_dict(d)
    recs = sp.run_task(plan, plan.tasks[0], concurrency=2)
    assert recs
    lines = [json.loads(x) for x in sp.out_path(plan, plan.tasks[0]).read_text().splitlines()]
    assert all(r["meta"]["teacher"] == "fake" and r["meta"]["aux_teacher"] == "fake_nothink" for r in lines)


def test_premise_uses_cross_family_judge(tmp_path, fake_server):
    """GeneratorConfig.judge: the premise verdict comes from the typed cross-family judge (its own server), not the
    aux teacher; records carry the judge name; a same-family judge is refused at validation."""
    import yaml

    from synthgen_helpers import write_client_config

    seen = {"judge": 0}
    base = behaviour_policy()

    def judge_policy(body):
        seen["judge"] += 1
        assert "chat_template_kwargs" not in body and body["reasoning_effort"] == "low"   # Mistral request rules
        return base(body)

    _s1, url = fake_server(behaviour_policy())
    _s2, jurl = fake_server(judge_policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    cfg = yaml.safe_load(cc.read_text())
    cfg["teachers"].append({"name": "mistral5flash_judge", "model": "teacher", "base_urls": [],
                            "sampling": {"temperature": 0.0, "max_tokens": 256},
                            "extra_body": {"reasoning_effort": "low"}, "message_format": "mistral",
                            "max_concurrency": 4, "timeout_s": 30})
    cc.write_text(yaml.safe_dump(cfg))
    d = {"seed": 3, "out_root": str(tmp_path / "out"), "client_config": str(cc), "sources": {},
         "tasks": [{"name": "t", "category": "sycophancy", "part": "P", "target": 3, "export": False,
                    "generator": {"class_name": "PremiseGenerator", "teacher": "fake", "true_ratio": 0.0,
                                  "judge": "premise_verify"}}]}
    plan = sp.plan_from_dict(d)
    assert sp.validate_plan(plan, None)[0] == []
    recs = sp.run_task(plan, plan.tasks[0], n=3, concurrency=2, judge_url=f"{jurl}/v1")
    assert len(recs) == 3 and seen["judge"] >= 3
    assert all(r["meta"]["judge"] == "premise_verify" for r in recs)
    assert any(r["keep"] for r in recs)
    d["tasks"][0]["generator"]["teacher"] = "mistral5flash"    # Mistral data judged by Mistral: refused
    cfg["teachers"].append({**cfg["teachers"][0], "name": "mistral5flash"})
    cfg["teachers"].append({**cfg["teachers"][1], "name": "mistral5flash_nothink"})
    cc.write_text(yaml.safe_dump(cfg))
    errs = sp.validate_plan(sp.plan_from_dict(d), None)[0]
    assert any("own family" in e for e in errs)
