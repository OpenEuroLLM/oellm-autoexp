"""Export-time near-dup removal of written prompts (NearDupStep, synthgen/neardup.py; cool2t_items.md §8.2): across
tasks and shards, against reference signatures (.sig.npy of the pool build, jsonl prompt files), in the pipeline."""

import json
import random

import numpy as np
import pytest

from oellm_autoexp.synthgen import neardup as nd
from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen import steps as st
from oellm_autoexp.synthgen.itempool import minhash32
from oellm_autoexp.synthgen.record import Record

BASE = ("I run a small bakery in Lyon and want to write a friendly newsletter for my regular customers about our new "
        "winter menu, including the chestnut tart, the spiced brioche and a hot chocolate with orange peel. Can you "
        "draft it in a warm tone, at most 200 words, and suggest a subject line? Topic {k}: {w}.")


def unique(k: int) -> str:
    rng = random.Random(k)
    words = " ".join(rng.choice(["river", "stone", "cloud", "ember", "maple", "quartz", "violet", "harbor", "falcon",
                                 "copper", "meadow", "lantern", "thistle", "glacier", "orbit"]) for _ in range(60))
    return f"Question {k}: {words}?"


def rec(i, prompt, keep=True, **meta):
    row = {"id": f"{i}#r", "messages": [{"role": "user", "content": prompt},
                                         {"role": "assistant", "content": "answer"}], "meta": meta}
    return Record(id=str(i), item_id=str(i), keep=keep, rows=[row] if keep else [])


def write(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r.to_dict(), ensure_ascii=False) + "\n" for r in recs))


def kept_ids(path):
    return {json.loads(x)["id"] for x in path.read_text().splitlines() if json.loads(x)["keep"]}


def test_neardup_across_tasks_shards_and_refs(tmp_path):
    p1 = BASE.format(k=1, w="chestnut")
    a = [rec("a0", p1), rec("a1", p1.replace("friendly", "cheerful")), rec("a2", unique(2)),
         rec("a3", unique(3)), rec("a4", unique(4), keep=False)]
    b = [rec("b0", unique(2) + " ok"), rec("b1", unique(5).replace("Question", "Query")), rec("b2", unique(6))]
    fa, fb = tmp_path / "A" / "x.jsonl", tmp_path / "B" / "x.jsonl"
    write(fa, a)
    write(fb, b)
    ref = tmp_path / "ref.jsonl"
    ref.write_text(json.dumps({"messages": [{"role": "user", "content": unique(5)}]}) + "\n")
    drops, summary = nd.neardup_plan({"A": fa, "B": fb}, [str(ref)], 0.8, workers=1)
    drops2, _ = nd.neardup_plan({"A": fa, "B": fb}, [str(ref)], 0.8, workers=3)     # byte ranges: same result
    assert drops == drops2
    assert summary["records"] == {"A": 4, "B": 3} and summary["references"] == 1
    assert summary["dropped"] == {"A": 1, "B": 2} and summary["dropped_vs_ref"] == {"A": 0, "B": 1}
    for task, f in (("A", fa), ("B", fb)):
        n = nd.rewrite(f, f.with_suffix(".dedup.jsonl"), drops[task])
        assert n == len(drops[task])
    out_a, out_b = fa.with_suffix(".dedup.jsonl"), fb.with_suffix(".dedup.jsonl")
    assert len(kept_ids(out_a) & {"a0", "a1"}) == 1 and {"a2", "a3"} <= kept_ids(out_a)
    assert kept_ids(out_b) == {"b2"}                     # b0 = a2 (A has priority), b1 = the reference
    lines = [json.loads(x) for x in out_b.read_text().splitlines()]
    assert lines[1]["drop"] == ["near_dup"] and lines[1]["meta"]["near_dup"]["via"] == "ref"
    assert lines[0]["meta"]["near_dup"] == {"of": "a2", "via": "A"}
    # untouched lines are byte-identical
    assert out_a.read_text().splitlines()[2] == fa.read_text().splitlines()[2]


def test_neardup_independent_of_shard_order(tmp_path):
    recs = [rec(f"x{k}", unique(100 + k % 3) + f" v{k}") for k in range(9)] + [rec("u", unique(9))]
    fa, fb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write(fa, recs)
    shuffled = recs[:]
    random.Random(1).shuffle(shuffled)
    write(fb, shuffled)
    for f in (fa, fb):
        d, _ = nd.neardup_plan({"t": f}, (), 0.8)
        nd.rewrite(f, f.with_suffix(".dedup.jsonl"), d["t"])
    assert kept_ids(fa.with_suffix(".dedup.jsonl")) == kept_ids(fb.with_suffix(".dedup.jsonl"))
    assert len(kept_ids(fa.with_suffix(".dedup.jsonl"))) == 4          # one per template + the unique one


def test_neardup_reference_signature_files(tmp_path):
    """The pool builder's .sig.npy files (chat_sft_v1 prompts) are references as is."""
    np.save(tmp_path / "c0.sig.npy", np.stack([minhash32(unique(7)), minhash32(unique(8))]))
    f = tmp_path / "t.jsonl"
    write(f, [rec("t0", unique(7)), rec("t1", unique(1))])
    d, s = nd.neardup_plan({"t": f}, [str(tmp_path / "c*.sig.npy")], 0.8)
    assert s["references"] == 2 and list(d["t"].values())[0]["via"] == "ref" and len(d["t"]) == 1
    with pytest.raises(FileNotFoundError):
        nd.ref_signatures([str(tmp_path / "missing*.npy")])


def _plan2(tmp_path, export_steps):
    gen = {"class_name": "SpecGenerator", "mode": "nothink"}
    return sp.plan_from_dict({"out_root": str(tmp_path / "out"), "tasks": [
        {"name": "s1", "category": "nothink", "part": "A", "target": 3, "tags": ["spec"], "generator": gen},
        {"name": "s2", "category": "if", "part": "A", "target": 3, "tags": ["spec"],
         "generator": dict(gen, mode="if")},
        {"name": "h", "category": "nothink", "part": "A", "target": 3, "generator": {"class_name": "NothinkGenerator"}}],
        "export": {"name": "synth_t", "steps": list(export_steps)}})


def test_neardup_step_in_export_pipeline(tmp_path):
    steps = [{"class_name": "RecordStepsStep"}, {"class_name": "NearDupStep", "refs": [str(tmp_path / "ref.jsonl")]},
             {"class_name": "ExportStep"}]
    plan = _plan2(tmp_path, steps)
    errors, _ = sp.validate_plan(plan)
    assert not errors
    p = BASE.format(k=0, w="x")
    (tmp_path / "ref.jsonl").write_text(json.dumps({"prompt": unique(3)}) + "\n")
    write(sp.out_path(plan, plan.tasks[0]), [rec("s1a", p), rec("s1b", unique(3))])
    write(sp.out_path(plan, plan.tasks[1]), [rec("s2a", p.replace("bakery", "patisserie")), rec("s2b", unique(4))])
    write(sp.out_path(plan, plan.tasks[2]), [rec("h0", p)])          # not tagged spec: untouched
    exported = {}

    def cmd(argv, check=True):
        if argv[1] == "export":
            src, ex = argv[argv.index("--records") + 1], argv[argv.index("--out") + 1]
            exported[ex.rsplit("/", 1)[-1]] = src
            ids = kept_ids(__import__("pathlib").Path(src))
            open(ex, "w").write("".join(json.dumps({"id": i}) + "\n" for i in sorted(ids)))
        return 0

    ctx = st.ExportContext(plan=plan, parts=["A"], name="synth_t", state=tmp_path / "state",
                           chat_root=str(tmp_path / "chat"), cmd=cmd)
    rep = st.run_pipeline(ctx, plan.export.steps)
    assert exported["s1.jsonl"].endswith("spec_nothink.dedup.jsonl")
    assert exported["h.jsonl"].endswith("nothink.jsonl")
    assert rep["tasks"]["s1"]["near_dup"] == {"records": 2, "dropped": 1, "dropped_vs_ref": 1}
    assert rep["tasks"]["s2"]["near_dup"]["dropped"] == 1            # s2a = s1a (s1 comes first)
    assert rep["tasks"]["s1"]["kept_rows"] == 1 and rep["tasks"]["s2"]["kept_rows"] == 1


def test_neardup_step_is_plan_scope_only(tmp_path):
    plan = _plan2(tmp_path, [])
    bad = sp.plan_from_dict({"out_root": str(tmp_path), "tasks": [
        {"name": "t", "category": "nothink", "part": "A", "target": 1, "generator": {"class_name": "NothinkGenerator"},
         "steps": [{"class_name": "NearDupStep"}]}]})
    with pytest.raises(Exception):
        sp.run_record_steps(bad, bad.tasks[0])
    assert plan.tasks[0].tags == ["spec"]
