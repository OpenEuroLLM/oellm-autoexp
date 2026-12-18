"""Fleet sharding of a plan (task x shard): deterministic partition, per-shard outputs / seeds / targets,
resumability, the merge and its summary, the driver's view (synthgen_run.py) and the CLI. CPU, fake teacher."""

import importlib.util
import json
import random

import pytest

from synthgen_helpers import ROOT, behaviour_policy, math_items, write_client_config

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen import seeds

N = 4


def _items(path, n=60):
    rows = [{"id": f"it{k}", "prompt": f"p{k}"} for k in range(n)]
    random.Random(1).shuffle(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _plan(tmp_path, target=40, n_items=60, **extra):
    d = {"seed": 5, "out_root": str(tmp_path / "out"), "shards": N,
         "sources": {"s": {"class_name": "JsonlSource", "paths": [str(_items(tmp_path / "items.jsonl", n_items))]}},
         "tasks": [{"name": "nt", "category": "nothink", "part": "shards", "source": "s", "target": target,
                    "generator": {"class_name": "NothinkGenerator"}},
                   {"name": "chat", "category": "general", "part": "shards", "target": 10,
                    "generator": {"class_name": "ChatGenerator"}},
                   {"name": "solo", "category": "nothink", "part": "X", "source": "s", "target": 3,
                    "generator": {"class_name": "NothinkGenerator"}}]}
    d.update(extra)
    return sp.plan_from_dict(d)


def test_shards_partition_the_task(tmp_path):
    plan = _plan(tmp_path)
    assert sp.validate_plan(plan, None)[0] == []
    assert sp.shard_parts(plan) == ["S00", "S01", "S02", "S03"]
    shards = [next(t for t in sp.part_tasks(plan, p) if t.shard_of == "nt") for p in sp.shard_parts(plan)]
    assert [t.name for t in shards] == ["nt.S00", "nt.S01", "nt.S02", "nt.S03"]
    assert sum(t.target for t in shards) == 40
    full = sp.select_task_items(plan, plan.tasks[0])
    head = {it["id"] for it in full[:40]}
    got = [[it["id"] for it in sp.select_task_items(plan, t)] for t in shards]
    assert sum(len(g) for g in got) == 60 and len(set().union(*map(set, got))) == 60       # disjoint, complete
    for t, g in zip(shards, got):
        assert all(seeds.item_shard(i, N) == t.shard for i in g)
        assert t.target == len(set(g) & head)                       # the head-40 split exactly
        assert sp.task_seed(plan, t) == sp.task_seed(plan, plan.tasks[0])   # item shards keep the task seed
        assert sp.out_path(plan, t) == tmp_path / "out/nt/shards" / t.part / "nothink.jsonl"
    # the explicit part keeps its task, a shard part does not see it
    assert [t.name for t in sp.part_tasks(plan, "X")] == ["solo"]
    assert "solo" not in {t.name for t in sp.part_tasks(plan, "S01")}
    # source-less: even split, its own seed per shard
    chat = [next(t for t in sp.part_tasks(plan, p) if t.shard_of == "chat") for p in sp.shard_parts(plan)]
    assert [t.target for t in chat] == [3, 3, 2, 2]
    assert len({sp.task_seed(plan, t) for t in chat}) == N
    assert sp.task_by_name(plan, "chat.S02").shard == 2


def test_shard_items_independent_of_file_order(tmp_path):
    plan = _plan(tmp_path)
    t = sp.task_by_name(plan, "nt.S01")
    argv = sp.task_argv(plan, t, url="http://h:1", concurrency=4, remaining=t.target)
    path = argv[argv.index("--items") + 1]
    assert path.endswith(f"_items/nt.S01.s{sp.task_seed(plan, t)}.jsonl")
    assert argv[argv.index("--out") + 1].endswith("nt/shards/S01/nothink.jsonl")
    first = open(path).read()
    lines = (tmp_path / "items.jsonl").read_text().splitlines()
    (tmp_path / "items.jsonl").write_text("\n".join(reversed(lines)) + "\n")
    plan2 = sp.plan_from_dict(sp.dump_plan(plan))          # a fresh load (no cached selection)
    sp.task_argv(plan2, sp.task_by_name(plan2, "nt.S01"), url="http://h:1", concurrency=4, remaining=1)
    assert open(path).read() == first


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d.update(shards=0), "needs plan.shards > 0"),
    (lambda d: d["sources"]["s"].update(selection="client"), "needs hash_rank selection"),
    (lambda d: d["tasks"][2].update(part="S01"), "also explicit task parts"),
    (lambda d: d["tasks"][0].update(shard_of="x"), "set by the shard expansion"),
    (lambda d: d.update(shard_part="S"), "duplicate part names"),
])
def test_invalid_sharded_plans(tmp_path, mutate, msg):
    d = sp.dump_plan(_plan(tmp_path))
    mutate(d)
    errors, _ = sp.validate_plan(sp.plan_from_dict(d), None)
    assert any(msg in e for e in errors), errors


def _pushback_plan(tmp_path, url, n_items=12):
    cc = write_client_config(tmp_path / "client.yaml", url)
    return sp.plan_from_dict({
        "seed": 3, "out_root": str(tmp_path / "out"), "client_config": str(cc), "shards": N,
        "sources": {"m": {"class_name": "JsonlSource", "paths": [str(math_items(tmp_path / "m.jsonl", n_items))]}},
        "tasks": [{"name": "pb", "category": "sycophancy", "part": "shards", "source": "m", "target": 10,
                   "export": False, "generator": {"class_name": "PushbackGenerator", "teacher": "fake",
                                                  "invalid_ratio": 1.0, "samples": 2, "min_hold": 1}}]})


def test_fake_teacher_shards_resume_and_merge(tmp_path, fake_server):
    _srv, url = fake_server(behaviour_policy())
    plan = _pushback_plan(tmp_path, url)
    assert sp.validate_plan(plan, None)[0] == []
    task = plan.tasks[0]
    shards = [sp.task_by_name(plan, f"pb.{p}") for p in sp.shard_parts(plan)]
    big = max(shards, key=lambda t: t.target)
    assert big.target >= 2
    # a segment that stops early: one item, then the next segment resumes the same shard
    sp.run_task(plan, big, n=1, concurrency=2)
    st = sp.shard_status(plan, task)[big.part]
    assert st["attempted"] == 1 and not st["complete"]
    for t in shards:
        done = st["attempted"] if t is big else 0
        sp.run_task(plan, t, n=t.target - done, concurrency=2)
    status = sp.shard_status(plan, task)
    assert all(v["complete"] for v in status.values())
    # merge: every shard's records, once; the attempted items = the head-10 of the unsharded selection
    r = sp.merge_shards(plan, task)
    head = {it["id"] for it in sp.select_task_items(plan, task)[:10]}
    merged = [json.loads(x) for x in sp.out_path(plan, task).read_text().splitlines()]
    assert {m["item_id"] for m in merged} == head
    assert r["attempted"] == 10 and r["records"] == len(merged) and r["cross_shard_dup_ids"] == 0
    assert r["missing"] == [] and r["incomplete"] == [] and len(r["sha256"]) == 64
    assert json.loads((sp.out_path(plan, task).parent / "_merged.json").read_text())["records"] == len(merged)
    # re-runnable (rebuilt from the shards, same bytes); a foreign file is refused
    before = sp.out_path(plan, task).read_text()
    assert sp.merge_shards(plan, task)["sha256"] == r["sha256"] and sp.out_path(plan, task).read_text() == before
    (sp.out_path(plan, task).parent / "_merged.json").unlink()
    with pytest.raises(FileExistsError):
        sp.merge_shards(plan, task)
    assert sp.merge_shards(plan, task, force=True)["records"] == len(merged)
    # the native client command of a shard re-loads the plan by the shard's name
    argv = sp.task_argv(plan, big, url="http://h:1", concurrency=2, remaining=1, plan_path="P.yaml")
    assert argv[argv.index("--task") + 1] == big.name and argv[argv.index("--seed") + 1] == str(sp.task_seed(plan, big))


def test_driver_and_cli(tmp_path, capsys):
    import yaml

    plan = _plan(tmp_path)
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(sp.dump_plan(plan)))
    spec = importlib.util.spec_from_file_location("synthgen_run_s", ROOT / "scripts/posttrain/traces/synthgen_run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    pl, tasks = m.load_plan(str(path), "S03")
    assert sorted(t["name"] for t in tasks) == ["chat.S03", "nt.S03"]
    nt = next(t for t in tasks if t["name"] == "nt.S03")
    assert str(m.out_path(pl, nt)).endswith("nt/shards/S03/nothink.jsonl") and nt["target"] == \
        sp.task_by_name(plan, "nt.S03").target
    assert m.main(["--plan", str(path), "--part", "S03", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "# nt.S03: 0/" in out and "nt/shards/S03/nothink.jsonl" in out
    spec = importlib.util.spec_from_file_location("synthgen_cli_s", ROOT / "scripts/posttrain/traces/synthgen.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    assert cli.main(["validate", "--plan", str(path), "--mix-groups", ""]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["sharded_tasks"] == ["nt", "chat"]
    assert cli.main(["shards", "--plan", str(path), "--task", "nt"]) == 0
    assert "0/40 attempted" in capsys.readouterr().out
    assert cli.main(["merge", "--plan", str(path), "--task", "nt", "--dry-run"]) == 0
    assert not sp.out_path(plan, plan.tasks[0]).exists()
    with pytest.raises(SystemExit):
        cli.main(["merge", "--plan", str(path), "--task", "solo"])


def test_driver_task_groups(tmp_path, capsys):
    """Two servers of one shard part serve disjoint task groups (synthgen_run.py --tasks / --tags / --weights /
    --group): each sees exactly the full plan's shard tasks (targets, seeds, out paths), the union is the full part."""
    import yaml

    plan = _plan(tmp_path)
    plan.tasks[1].tags = ["spec"]
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(sp.dump_plan(plan)))
    spec = importlib.util.spec_from_file_location("synthgen_run_g", ROOT / "scripts/posttrain/traces/synthgen_run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    _, full = m.load_plan(str(path), "S02")
    _, g1 = m.load_plan(str(path), "S02", tasks=["nt"])
    _, g2 = m.load_plan(str(path), "S02", tags=["spec"], weights={"chat": 7.5})
    assert [t["name"] for t in g1] == ["nt.S02"] and [t["name"] for t in g2] == ["chat.S02"]
    assert sorted(t["name"] for t in g1 + g2) == sorted(t["name"] for t in full)
    by = {t["name"]: t for t in full}
    for t in g1 + g2:
        f = by[t["name"]]
        assert (t["target"], sp.task_seed(plan, t["_typed"])) == (f["target"], sp.task_seed(plan, f["_typed"]))
        assert sp.out_path(plan, t["_typed"]) == sp.out_path(plan, f["_typed"])
    assert g2[0]["weight"] == 7.5 and g1[0]["weight"] == by["nt.S02"]["weight"]
    assert m.split_concurrency(g2, 384) == {"chat.S02": 384}
    with pytest.raises(SystemExit):
        m.load_plan(str(path), "S02", tasks=["nope"])
    with pytest.raises(SystemExit):
        m.load_plan(str(path), "S02", tasks=["nt"], weights={"chat": 2})     # weight of a task not served
    with pytest.raises(SystemExit):
        m.parse_weights("chat=0")
    assert m.parse_weights("nt=1.5, chat=2") == {"nt": 1.5, "chat": 2.0}
    # the CLI: dry-run of one group lists only its tasks
    assert m.main(["--plan", str(path), "--part", "S02", "--tasks", "nt", "--group", "g1", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "# nt.S02:" in out and "chat.S02" not in out
    # a legacy plan refuses the filter
    with pytest.raises(SystemExit):
        m.load_plan(str(ROOT / "config/posttrain/traces/synthgen_tranche1.yaml"), "A", tasks=["nothink"])


def test_driver_and_shard_targets_need_no_numpy(tmp_path):
    """The fleet driver and the run-task clients run in the MN5 autoexp env, which has no numpy: a pre-sharded
    source's shard targets must not import it (12-18: `apportion` came from itempool -> numpy -> every fleet run
    would have died at plan load)."""
    import subprocess
    import sys
    import textwrap

    import yaml

    pool = tmp_path / "pool"
    pool.mkdir()
    rows = [{"id": f"it{k}", "prompt": f"p{k}"} for k in range(30)]
    per = {f"S{k:02d}": [r for r in rows if seeds.item_shard(r["id"], 2) == k] for k in range(2)}
    for part, rs in per.items():
        (pool / f"{part}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    (pool / "_counts.json").write_text(json.dumps({"per_shard": {p: len(rs) for p, rs in per.items()}}))
    plan = {"seed": 5, "out_root": str(tmp_path / "out"), "shards": 2,
            "sources": {"s": {"class_name": "ShardedJsonlSource", "dir": str(pool), "shards": 2},
                        "f": {"class_name": "FacetSource", "family": "data_task", "n": 50, "shards": 2,
                              "taxonomy": str(ROOT / "config/posttrain/synthgen/items/session_facets_v1.yaml")}},
            "tasks": [{"name": "nt", "category": "nothink", "part": "shards", "source": "s", "target": 20,
                       "generator": {"class_name": "NothinkGenerator"}},
                      {"name": "sd", "category": "tool", "part": "shards", "source": "f", "target": 10,
                       "generator": {"class_name": "DataTaskGenerator"}}]}
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(plan))
    code = textwrap.dedent(f"""
        import sys, importlib.util
        sys.modules["numpy"] = None          # import numpy -> ImportError, like the autoexp env
        sys.path.insert(0, {str(ROOT)!r})
        spec = importlib.util.spec_from_file_location("sr", {str(ROOT / "scripts/posttrain/traces/synthgen_run.py")!r})
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        _, tasks = m.load_plan({str(path)!r}, "S01")
        print(sorted((t["name"], t["target"]) for t in tasks))
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    got = dict(eval(r.stdout.strip().splitlines()[-1]))
    full = sp.load_plan(path)
    assert sum(sp.shard_target(full, full.tasks[0], k) for k in range(2)) == 20
    assert got["nt.S01"] == sp.shard_target(full, full.tasks[0], 1)
    assert got["sd.S01"] == sp.shard_target(full, full.tasks[1], 1)
