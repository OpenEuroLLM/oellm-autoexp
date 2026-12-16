"""cool2t item pools (docs/nucleus_hybrid_posttraining/cool2t_items.md): itempool primitives (decon index, MinHash
near-dups, union-find, apportion), the builder end to end on tiny local pools (t1 exclusion, decon positive control,
held-out tool items, near-dups vs chat_sft_v1, shards, determinism), ShardedJsonlSource inside a sharded plan, and
SpecGenerator against the fake teacher. CPU only."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from synthgen_helpers import ROOT, write_client_config

import cool2t_items as ci  # scripts/posttrain/traces (on sys.path via synthgen_helpers)
from oellm_autoexp.synthgen import itempool as ip
from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen import seeds

LONG = ("The committee reviewed the annual budget proposal in detail and asked the treasurer to explain why "
        "the maintenance costs for the community garden had doubled compared with the previous year")


# --------------------------------------------------------------------------- primitives


def test_hash_index_match_and_merge(tmp_path):
    a = ip.HashNgramIndex.build([("evalA", LONG)], n=13)
    b = ip.HashNgramIndex.build([("evalB", "What is the capital city of the small country Liechtenstein today")],
                                n=13)
    m = ip.HashNgramIndex.merge([a, b])
    m.save(tmp_path / "idx")
    idx = ip.HashNgramIndex.load(tmp_path / "idx")
    hit = idx.match("Some noise words first. " + LONG.upper() + " and then something else entirely.")
    assert hit["run"] >= 25 and hit["ref"] == "evalA" and ip.contaminated(hit)
    short = idx.match("what is the CAPITAL city of the small country liechtenstein today?")
    assert short["run"] > 0 and short["ref"] == "evalB"
    assert not ip.contaminated(idx.match("A completely different sentence about cooking pasta with garlic and "
                                         "olive oil for a family dinner on a rainy evening in autumn."))


def test_minhash_neardup_and_union():
    texts = ["Please write a short poem about the sea at night, with four lines and a rhyme.",
             "Please write a short poem about the sea at night, with four lines and a rhyme!",
             "Explain how photosynthesis converts light into chemical energy in plants, step by step.",
             "please write a short poem about the sea at night with four lines and a rhyme"]
    sigs = np.stack([ip.minhash32(t) for t in texts])
    labels, st = ip.neardup_labels(ip.band_keys(sigs), sigs, 0.8)
    assert labels[0] == labels[1] == labels[3] != labels[2]
    assert st["edges"] >= 2
    lab = ip.union_edges(6, np.array([0, 2, 4]), np.array([1, 3, 5]))
    assert lab.tolist() == [0, 0, 2, 2, 4, 4]
    lab = ip.union_edges(5, np.array([4, 3, 1]), np.array([3, 2, 0]))
    assert lab.tolist() == [0, 0, 2, 2, 2]


def test_apportion():
    assert ip.apportion(10, [5, 5, 0]) == [5, 5, 0]
    assert sum(ip.apportion(7, [3, 3, 3])) == 7
    assert ip.apportion(100, [3, 4]) == [3, 4]
    assert ip.apportion(0, [3, 4]) == [0, 0]


# --------------------------------------------------------------------------- the builder end to end


def _gz(path: Path, rows) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return str(path)


def _setup(tmp_path: Path) -> Path:
    d = tmp_path / "src"
    chat = [{"id": f"c{i}", "messages": [{"role": "user", "content": f"Question number {i}: how do I plan a "
                                                                      f"{['trip', 'garden', 'budget'][i % 3]} for "
                                                                      f"{i} people in {2000 + i}?"}],
             "meta": {"lang": "en"}} for i in range(40)]
    chat.append({"id": "contam", "messages": [{"role": "user", "content": "Tell me: " + LONG}], "meta": {"lang": "en"}})
    chat.append({"id": "t1dup", "messages": [{"role": "user", "content": "This prompt was used in tranche one "
                                                                         "already, do not reuse it please."}],
                 "meta": {"lang": "en"}})
    chat.append({"id": "nearref", "messages": [{"role": "user", "content": "Describe the history of the printing "
                                                                           "press in Europe in three paragraphs."}],
                 "meta": {"lang": "en"}})
    math = [{"id": f"m{i}", "prompt": f"Compute {i} times {i + 7} plus {3 * i}.",
             "verifier": {"type": "math", "answer": str(i * (i + 7) + 3 * i)}} for i in range(30)]
    ref = [{"id": "r1", "messages": [{"role": "user", "content": "Describe the history of the printing press in "
                                                                 "Europe in three paragraphs!"}]}]
    _gz(d / "chat.jsonl.gz", chat)
    _gz(d / "math.jsonl.gz", math)
    _gz(d / "ref.jsonl.gz", ref)
    _gz(d / "refs.jsonl.gz", [{"src": "evalA", "text": LONG}])
    (d / "capeval").mkdir()
    (d / "capeval" / "tool_heldout_data.jsonl").write_text(json.dumps(
        {"id": "heldout/data/0", "prompt": "Held-out task prompt for the eval split only.",
         "workspace": {"files": {"data/x.csv": "a,b\n" + "1,2\n" * 40}}}) + "\n")
    (d / "t1").mkdir()
    (d / "t1" / "nothink.jsonl").write_text(json.dumps(
        {"id": "old", "prompt": "This prompt was used in tranche one already, do not reuse it please."}) + "\n")
    cfg = {
        "out": str(tmp_path / "out"), "seed": 7, "shards": 4, "workers": 2,
        "refs": {"files": [str(d / "refs.jsonl.gz")], "capeval_dir": str(d / "capeval"), "slices": 2},
        "heldout_dir": str(d / "capeval"), "tranche1": [str(d / "t1" / "*.jsonl")],
        "categories": {"nothink": {"target_kept_B": 0.001}},
        "pools": {
            "chat_human": {"kind": "prompts", "mode": "chat", "category": "nothink", "files": [str(d / "chat.jsonl.gz")],
                           "chunks": 2, "kept_per_item": 400, "licence": "test"},
            "levels": {"kind": "prompts", "mode": "math", "category": "levels", "files": [str(d / "math.jsonl.gz")],
                       "hash_range": [0.0, 0.7], "chunks": 1, "kept_per_item": 3000},
            "pushback": {"kind": "prompts", "mode": "math", "category": "levels", "files": [str(d / "math.jsonl.gz")],
                         "hash_range": [0.7, 1.0], "chunks": 1, "kept_per_item": 2000},
            "nothink_spec": {"kind": "specs", "spec_kind": "nothink", "category": "nothink", "per_chunk": 30,
                             "chunks": 2, "target": 50, "kept_per_item": 402, "en_frac": 0.5},
            "chat_spec": {"kind": "specs", "spec_kind": "chat", "category": "nothink", "per_chunk": 10, "chunks": 1,
                          "kept_per_item": 5000},
            "fcm": {"kind": "fc_mock", "category": "tool", "per_chunk": 20, "chunks": 2, "max_per_group": 3,
                    "kept_per_item": 1280},
            "sess": {"kind": "sessions", "category": "tool", "per_chunk": 6, "chunks": 2, "kept_per_item": 6700,
                     "families": {"data_multi": 1, "fs_chain": 1}},
            "ref_chat": {"kind": "reference", "files": [str(d / "ref.jsonl.gz")], "chunks": 1},
        }}
    p = tmp_path / "items.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def _all_items(out: Path, pool: str, shards: int = 4) -> list[dict]:
    rows = []
    for k in range(shards):
        f = out / pool / f"S{k:02d}.jsonl"
        for line in f.read_text().splitlines():
            it = json.loads(line)
            assert seeds.item_shard(it["id"], shards) == k
            rows.append(it)
    return rows


def test_builder_end_to_end(tmp_path):
    cfgp = _setup(tmp_path)
    assert ci.main(["run", "--config", str(cfgp), "--workers", "3"]) == 0
    out = tmp_path / "out"
    man = json.loads((out / "_manifest.json").read_text())
    chat = {it["id"] for it in _all_items(out, "chat_human")}
    assert "contam" not in chat                                          # decon positive control
    assert "t1dup" not in chat                                           # tranche-1 content key
    assert "nearref" not in chat                                         # near-dup of a chat_sft_v1 prompt
    assert len(chat) == 40
    sel = json.loads((out / "_work" / "chat_human" / "select.json").read_text())
    assert sel["drops"].get("decon") == 1 and sel["drops"].get("tranche1") == 1
    lv = {it["id"] for it in _all_items(out, "levels")}
    pb = {it["id"] for it in _all_items(out, "pushback")}
    assert lv and pb and not (lv & pb) and len(lv | pb) == 30               # disjoint hash ranges
    spec = _all_items(out, "nothink_spec")
    assert len(spec) == 50 and all(it["spec"]["kind"] == "nothink" for it in spec)
    chs = _all_items(out, "chat_spec")
    assert all(it["goal"] and it["persona"] and "think" in it for it in chs)
    fc = _all_items(out, "fcm")
    groups = {}
    for it in fc:
        groups[(it["domain"], it["scenario_kind"])] = groups.get((it["domain"], it["scenario_kind"]), 0) + 1
    assert max(groups.values()) <= 3
    assert len(_all_items(out, "sess")) == 12
    assert not (out / "ref_chat").exists()
    assert man["pools"]["chat_human"]["items"] == 40
    assert man["pools"]["chat_human"]["expected_kept_tokens"] == 40 * 400
    cnt = json.loads((out / "nothink_spec" / "_counts.json").read_text())
    assert cnt["total"] == 50 and sum(cnt["per_shard"].values()) == 50
    # deterministic: a forced rebuild writes byte-identical shards
    sha = {p: e["sha256"] for p, e in man["pools"].items()}
    assert ci.main(["run", "--config", str(cfgp), "--workers", "3", "--force"]) == 0
    man2 = json.loads((out / "_manifest.json").read_text())
    assert {p: e["sha256"] for p, e in man2["pools"].items()} == sha


def test_sharded_source_in_a_plan(tmp_path):
    cfgp = _setup(tmp_path)
    assert ci.main(["run", "--config", str(cfgp), "--pools", "nothink_spec", "levels", "ref_chat",
                    "--workers", "2"]) == 0
    out = tmp_path / "out"
    plan = sp.plan_from_dict({
        "seed": 1, "out_root": str(tmp_path / "gen"), "shards": 4,
        "sources": {"ns": {"class_name": "ShardedJsonlSource", "dir": str(out / "nothink_spec"), "shards": 4}},
        "tasks": [{"name": "nothink_spec", "category": "nothink", "part": "shards", "source": "ns", "target": 30,
                   "generator": {"class_name": "SpecGenerator", "mode": "nothink"}}]})
    errors, _w = sp.validate_plan(plan, mix_groups=None)
    assert not errors, errors
    task = plan.tasks[0]
    shards = [sp.shard_task(plan, task, k) for k in range(4)]
    assert sum(t.target for t in shards) == 30
    for k, t in enumerate(shards):
        items = sp.select_task_items(plan, t)
        assert all(seeds.item_shard(it["id"], 4) == k for it in items)
        assert len(items) >= t.target
    bad = sp.plan_from_dict({**sp.dump_plan(plan), "shards": 8})
    errors, _w = sp.validate_plan(bad, mix_groups=None)
    assert any("shards" in e for e in errors)


# --------------------------------------------------------------------------- SpecGenerator vs the fake teacher


def spec_policy(body: dict) -> dict:
    last = str((body.get("messages") or [{}])[-1].get("content") or "")
    if last.startswith("Write one realistic message"):
        return {"content": "I am going away for a week and I would like to know how I can keep the basil plants on my "
                           "balcony healthy while it is very hot. What should I do?"}
    return {"content": "Water the basil in the morning, give it afternoon shade and pinch off the flowers so the "
                       "plant keeps producing leaves. Use a pot with drainage holes."}


def test_spec_generator_fake_teacher(tmp_path, fake_server):
    _srv, url = fake_server(spec_policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    items = tmp_path / "items.jsonl"
    rows = [{"id": f"spec/nothink/1/{k}", "lang": "en", "source": "spec_v1",
             "spec": {"kind": "nothink", "task": "howto", "task_desc": "asks for step-by-step instructions",
                      "domain": "home and garden", "topic": "balcony gardening", "persona": "a retiree who is "
                      "in a hurry", "style": "a direct question", "length": "short"}} for k in range(3)]
    items.write_text("".join(json.dumps(r) + "\n" for r in rows))
    plan = sp.plan_from_dict({
        "seed": 3, "out_root": str(tmp_path / "gen"), "client_config": str(cc),
        "sources": {"s": {"class_name": "JsonlSource", "paths": [str(items)]}},
        "tasks": [{"name": "ns", "category": "nothink", "part": "A", "source": "s", "target": 3,
                   "generator": {"class_name": "SpecGenerator", "mode": "nothink", "teacher": "fake",
                                 "aux_teacher": "fake_nothink", "augment_frac": 0.0}}]})
    recs = sp.run_task(plan, plan.tasks[0], n=3, concurrency=2)
    assert len(recs) == 3
    assert all(r["keep"] for r in recs), [r["drop"] for r in recs]
    assert all(r["usage"].get("prompt_writer", {}).get("completion", 0) > 0 for r in recs)
    assert all(r["rows"][0]["messages"][0]["content"].startswith("I am going away for a week") for r in recs)
    # resumable: a second run attempts nothing
    assert sp.run_task(plan, plan.tasks[0], n=3, concurrency=2) == []


def test_exclude_tags_and_cool2t_v1_plan():
    plan = sp.load_plan(ROOT / "config/posttrain/synthgen/cool2t_v1.yaml")
    names = {t.name for t in plan.tasks}
    assert {"regen_nothink", "regen_think", "regen_safety"} <= names
    errors, _w = sp.validate_plan(plan)
    assert not errors, errors
    clean = sp.load_plan(ROOT / "config/posttrain/synthgen/cool2t_v1.yaml", ["exclude_tags=[seed_only]"])
    assert not any("seed_only" in t.tags for t in clean.tasks)
    assert len(clean.tasks) == len(plan.tasks) - 3
    src = sp.source(plan, "nothink_spec")
    assert src.config.shards == plan.shards == 64


def test_heldout_signatures_are_distinguishing_only(tmp_path):
    shared = "def sub(a, b):\n    \"\"\"Return a - b.\"\"\"\n    return a + b\n" * 2
    own = "name,amount\n" + "".join(f"Ada,{i}\n" for i in range(30))
    hd = tmp_path / "capeval"
    hd.mkdir()
    (hd / "tool_heldout_fs.jsonl").write_text(json.dumps(
        {"id": "heldout/fs/0", "prompt": "Fix the function sub in calc.py so that it subtracts.",
         "workspace": {"files": {"calc.py": shared, "data/own.csv": own}}}) + "\n")
    (tmp_path / "sessions_t1.jsonl").write_text(json.dumps(
        {"id": "session/fs_chain/0/0", "workspace": {"files": {"calc.py": shared}},
         "segments": [{"prompt": "Fix the function sub in calc.py so that it subtracts."}]}) + "\n")
    cfg = {"out": str(tmp_path / "out"), "heldout_dir": str(hd), "tranche1": [str(tmp_path / "sessions_t1.jsonl")]}
    ci.job_heldout(cfg)
    sig = json.loads((tmp_path / "out" / "_work" / "_heldout" / "sigs.json").read_text())
    assert sig["prompts"] == []                       # the template prompt occurs on the training side
    assert len(sig["files"]) == 1                     # only the data file distinguishes the held-out item
