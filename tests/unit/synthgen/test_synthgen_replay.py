"""Replay (§4): the first n items and their request seeds re-derive from the plan; another seed does not."""

import json

from synthgen_helpers import behaviour_policy, math_items, write_client_config

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.traces.client import OpenAIClient


def test_replay(tmp_path, fake_server):
    _srv, url = fake_server(behaviour_policy())
    cc = write_client_config(tmp_path / "c.yaml", url)
    d = {"seed": 5, "out_root": str(tmp_path / "out"), "client_config": str(cc),
         "sources": {"m": {"class_name": "JsonlSource", "paths": [str(math_items(tmp_path / "i.jsonl", 12))], "n": 8}},
         "tasks": [{"name": "pb", "category": "sycophancy", "part": "P", "source": "m", "target": 8, "export": False,
                    "generator": {"class_name": "PushbackGenerator", "teacher": "fake", "samples": 2,
                                  "min_hold": 1}}]}
    plan = sp.plan_from_dict(d)
    t = plan.tasks[0]
    sp.run_task(plan, t, n=8, concurrency=4)
    client = OpenAIClient([url], "teacher", max_concurrency=2)
    res = sp.replay(plan, t, n=5, client=client)
    assert res["mismatches"] == [] and len(res["recorded"]) == 5
    assert res["items"] == [it["id"] for it in sp.select_task_items(plan, t)[:5]]
    # a different plan seed: other items / other request seeds
    d["seed"] = 6
    other = sp.plan_from_dict(d)
    res2 = sp.replay(other, other.tasks[0], n=5, out=sp.out_path(plan, t), client=client)
    assert res2["mismatches"] or res2["items"] != res["items"]
    recs = [json.loads(x) for x in sp.out_path(plan, t).read_text().splitlines()]
    assert all(r["seed"] == sp.task_seed(plan, t) for r in recs)
