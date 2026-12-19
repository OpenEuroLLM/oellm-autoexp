"""Semantic breadth metrics and the export-time SemanticDedupStep (synthgen/semantic.py, semdedup.py;
docs/nucleus_hybrid_posttraining/semantic_breadth.md). CPU, the hash embedder (no model)."""

import json
import random
import subprocess
import sys

import numpy as np

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen import semantic as sm
from oellm_autoexp.synthgen import steps as st
from oellm_autoexp.synthgen.record import Record
from oellm_autoexp.synthgen.semdedup import EmbedderConfig, SemanticDedupStepConfig

WORDS = ["river", "stone", "cloud", "ember", "maple", "quartz", "violet", "harbor", "falcon", "copper", "meadow",
         "lantern", "thistle", "glacier", "orbit", "saffron", "tundra", "beacon", "willow", "cobalt"]


def text(k: int, n: int = 40) -> str:
    rng = random.Random(k)
    return "Question " + " ".join(rng.choice(WORDS) + str(rng.randrange(50)) for _ in range(n)) + "?"


def rec(i, prompt, keep=True, spec=None):
    row = {"id": f"{i}#r", "messages": [{"role": "user", "content": prompt},
                                         {"role": "assistant", "content": "answer"}], "meta": {}}
    return Record(id=str(i), item_id=str(i), keep=keep, rows=[row] if keep else [],
                  meta={"spec": spec} if spec else {})


def write(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r.to_dict(), ensure_ascii=False) + "\n" for r in recs))


def kept_ids(path):
    return {json.loads(x)["id"] for x in path.read_text().splitlines() if json.loads(x)["keep"]}


def test_breadth_metrics_order_sets():
    emb = sm.make_embedder(EmbedderConfig(kind="hash", dim=256))
    distinct = emb.encode([text(k) for k in range(60)])
    templated = emb.encode([text(1)[:-1] + f" variant {k}" for k in range(60)])
    a, b = sm.breadth(distinct, (0.9,)), sm.breadth(templated, (0.9,))
    assert a["n"] == b["n"] == 60
    assert a["nn_mean"] < b["nn_mean"] and a["vendi"] > b["vendi"]
    assert b["nn_gt_0.9"] == 1.0 and b["clusters_0.9"] == 1 and a["clusters_0.9"] == 60
    m = sm.matched_breadth(distinct, 20, reps=5)
    assert m["n"] == 20 and m["reps"] == 5 and "sd_nn_mean" in m
    assert sm.matched_breadth(distinct, 100)["too_small"]


def test_semantic_dedup_rule_and_caps():
    emb = sm.make_embedder(EmbedderConfig(kind="hash", dim=512))
    base = [text(k) for k in range(30)]
    dups = [base[k] + " Thanks!" for k in range(10)]               # 10 near-identical rewordings
    e = emb.encode(base + dups)
    rank = np.arange(len(e), dtype=np.uint64)                       # base first: the originals survive
    of, res = sm.semantic_dedup(e, rank, k=4, threshold=0.9)
    assert (of[:30] == -1).all()
    assert (of[30:] >= 0).all() and set(of[30:].tolist()) <= set(range(10))
    assert res["stats"]["dup"] == 10 and res["stats"]["capped"] == 0
    # deterministic, and a hard cap per cluster keeps the highest-priority survivors
    of2, _ = sm.semantic_dedup(e, rank, k=4, threshold=0.9)
    assert (of2 == of).all()
    of3, res3 = sm.semantic_dedup(e, rank, k=1, threshold=0.9, max_per_cluster=12)
    assert res3["stats"]["cap"] == 12 and (of3 == -1).sum() == 12 and (of3[:12] == -1).all()


def _plan(tmp_path, steps):
    gen = {"class_name": "SpecGenerator", "mode": "nothink"}
    return sp.plan_from_dict({"out_root": str(tmp_path / "out"), "tasks": [
        {"name": "s1", "category": "nothink", "part": "A", "target": 3, "tags": ["spec"], "generator": gen},
        {"name": "s2", "category": "if", "part": "A", "target": 3, "tags": ["spec"], "generator": dict(gen, mode="if")},
        {"name": "h", "category": "nothink", "part": "A", "target": 3, "generator": {"class_name": "NothinkGenerator"}}],
        "export": {"name": "synth_t", "steps": list(steps)}})


def test_semantic_dedup_step_in_export_pipeline(tmp_path):
    steps = [{"class_name": "RecordStepsStep"},
             {"class_name": "SemanticDedupStep", "embedder": {"kind": "hash", "dim": 512}, "per_task": False,
              "cluster_size": 4, "threshold": 0.9},
             {"class_name": "ExportStep"}]
    plan = _plan(tmp_path, steps)
    errors, _ = sp.validate_plan(plan)
    assert not errors
    spec = {"task": "howto", "domain": "cooking"}
    s1 = [rec(f"a{k}", text(k), spec=spec) for k in range(8)] + [rec("adrop", text(99), keep=False)]
    s2 = [rec("b0", text(0) + " please"), rec("b1", text(50)), rec("b2", text(51))]
    write(sp.out_path(plan, plan.tasks[0]), s1)
    write(sp.out_path(plan, plan.tasks[1]), s2)
    write(sp.out_path(plan, plan.tasks[2]), [rec("h0", text(0))])        # not tagged spec: untouched
    exported = {}

    def cmd(argv, check=True):
        if argv[1] == "export":
            src, ex = argv[argv.index("--records") + 1], argv[argv.index("--out") + 1]
            exported[ex.rsplit("/", 1)[-1]] = src
            open(ex, "w").write("".join(json.dumps({"id": i}) + "\n"
                                        for i in sorted(kept_ids(__import__("pathlib").Path(src)))))
        return 0

    ctx = st.ExportContext(plan=plan, parts=["A"], name="synth_t", state=tmp_path / "state",
                           chat_root=str(tmp_path / "chat"), cmd=cmd)
    rep = st.run_pipeline(ctx, plan.export.steps)
    assert exported["s1.jsonl"].endswith("spec_nothink.semdedup.jsonl")
    assert exported["h.jsonl"].endswith("nothink.jsonl")
    assert rep["tasks"]["s2"]["semantic_dup"] == {"records": 3, "dropped": 1}     # b0 = a0 (s1 has priority)
    assert rep["tasks"]["s1"]["semantic_dup"]["dropped"] == 0
    out2 = sp.out_path(plan, plan.tasks[1]).with_suffix(".semdedup.jsonl")
    lines = [json.loads(x) for x in out2.read_text().splitlines()]
    assert lines[0]["drop"] == ["near_dup"] and lines[0]["meta"]["semantic_dup"]["of"] == "a0"
    assert lines[0]["meta"]["semantic_dup"]["why"] == "dup" and lines[0]["meta"]["semantic_dup"]["sim"] > 0.9
    assert out2.read_text().splitlines()[1] == sp.out_path(plan, plan.tasks[1]).read_text().splitlines()[1]
    stats = rep["semantic_dedup"]["s1+s2"]
    assert stats["records"] == {"s1": 8, "s2": 3} and stats["embedder"] == "hash512"
    assert all({"size", "density", "facets", "examples"} <= set(c) for c in stats["densest"])


def test_semantic_dedup_step_dry_run_stats_and_validation(tmp_path):
    plan = _plan(tmp_path, [{"class_name": "SemanticDedupStep", "embedder": {"kind": "hash"}, "dry_run_stats": True}])
    write(sp.out_path(plan, plan.tasks[0]), [rec(f"a{k}", text(k % 2)) for k in range(4)])
    ctx = st.ExportContext(plan=plan, parts=["A"], name="t", state=tmp_path / "state", chat_root="", cmd=None)
    st.run_pipeline(ctx, plan.export.steps)
    assert str(ctx.records["s1"]).endswith("spec_nothink.jsonl")         # nothing rewritten
    assert ctx.report["semantic_dedup"]["s1"]["dup"] == 2
    bad = SemanticDedupStepConfig(threshold=1.5)
    try:
        bad.instantiate(st.StepInterface).validate()
    except ValueError:
        pass
    else:
        raise AssertionError("threshold 1.5 accepted")


def test_semdedup_imports_without_numpy():
    """The fleet driver's env has no numpy and registers every step (synthgen_mn5.md §8.1)."""
    code = ("import sys; sys.modules['numpy'] = None; sys.modules['torch'] = None\n"
            "from oellm_autoexp.synthgen import plan as sp; sp.ensure_registrations()\n"
            "from oellm_autoexp.synthgen.semdedup import SemanticDedupStepConfig; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=str(sp.REPO_ROOT))
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]
