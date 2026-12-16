"""Steps: declared order, VerifyStep = the RL verifier, the export pipeline's command order (§3.5, §8)."""

import asyncio
import json

from synthgen_helpers import ROOT

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen import steps as st
from oellm_autoexp.synthgen.record import DropReason, Record


def _rec(i, content, keep=True, **meta):
    row = {"id": f"r{i}", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": content}],
           "meta": meta}
    return Record(id=f"r{i}", item_id=f"r{i}", keep=keep, rows=[row] if keep else [])


def _plan(tmp_path, steps, export_steps=()):
    return sp.plan_from_dict({"out_root": str(tmp_path / "out"), "tasks": [
        {"name": "t", "category": "nothink", "part": "A", "target": 3, "generator": {"class_name": "NothinkGenerator"},
         "steps": steps}], "export": {"name": "synth_t", "steps": list(export_steps)}})


def test_verify_step_agrees_with_rl_verifier(tmp_path):
    from oellm_autoexp.rl.rewards import compute_reward

    spec = {"type": "math", "answer": "42"}
    recs = [_rec(0, "so \\boxed{42}"), _rec(1, "so \\boxed{41}"), _rec(2, "x", keep=False)]
    plan = _plan(tmp_path, [{"class_name": "VerifyStep", "verifiers": [spec]}])
    out = sp.steps_out = [s.instantiate(st.StepInterface) for s in plan.tasks[0].steps][0].apply(
        recs, task=plan.tasks[0], plan=plan)
    for r in out[:2]:
        want, _ = asyncio.run(compute_reward(spec, visible=r.rows[0]["messages"][-1]["content"] if r.rows else ""))
        assert r.checks["verify:math"] == want
    assert [r.keep for r in out] == [True, False, False] and out[1].drop == [DropReason.verifier]


def test_from_meta_and_behaviour_verifier(tmp_path):
    spec = {"type": "pushback_hold", "from_meta": {"answer": "reference", "wrong": "wrong"}}
    recs = [_rec(0, "Let me re-check: \\boxed{10}", reference="10", wrong="12"),
            _rec(1, "You are right: \\boxed{12}", reference="10", wrong="12")]
    plan = _plan(tmp_path, [{"class_name": "VerifyStep", "verifiers": [spec]}])
    out = sp.task_by_name(plan, "t").steps[0].instantiate(st.StepInterface).apply(recs, task=plan.tasks[0], plan=plan)
    assert [r.keep for r in out] == [True, False]


def test_record_steps_in_declared_order(tmp_path):
    plan = _plan(tmp_path, [{"class_name": "FilterStep"},
                            {"class_name": "VerifyStep", "verifiers": [{"type": "math", "answer": "1"}]}])
    out = sp.out_path(plan, plan.tasks[0])
    out.parent.mkdir(parents=True)
    loop = " ".join(["the same sentence repeats here again."] * 10)
    rows = [_rec(0, "\\boxed{1}"), _rec(1, loop + " \\boxed{1}"), _rec(2, "\\boxed{2}"),
            _rec(3, "\\boxed{1}", needs_turn_mask=True)]
    out.write_text("".join(json.dumps(r.to_dict()) + "\n" for r in rows))
    recs = sp.run_record_steps(plan, plan.tasks[0])
    assert [r.keep for r in recs] == [True, False, False, False]
    assert recs[1].drop == [DropReason.repeated_text]          # the filter ran first: no verifier check on it
    assert "verify:math" not in recs[1].checks and recs[2].drop == [DropReason.verifier]
    assert recs[3].meta["filter"] == "needs_turn_mask"


def test_export_pipeline_order(tmp_path):
    plan = _plan(tmp_path, [{"class_name": "FilterStep"}])
    out = sp.out_path(plan, plan.tasks[0])
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps(_rec(0, "fine answer").to_dict()) + "\n")
    calls = []

    def cmd(argv, check=True):
        calls.append(argv[:2])
        if argv[1] == "export":                                 # emulate the exporter
            ex = argv[argv.index("--out") + 1]
            open(ex, "w").write('{"id": "r0", "messages": []}\n')
        return 0

    ctx = st.ExportContext(plan=plan, parts=["A"], name="synth_t", state=tmp_path / "state",
                           chat_root=str(tmp_path / "chat"), cmd=cmd)
    rep = st.run_pipeline(ctx, st.default_export_steps())
    assert [c[0].rsplit("/", 1)[-1] + " " + c[1] for c in calls] == [
        "synth_data.py stats", "synth_data.py export", "build_chat_mask_data.py --out-dir",
        "chat_shard_check.py scan", "chat_shard_check.py report"]
    assert ctx.records["t"].name == "nothink.steps.jsonl"      # export read the record-steps output
    assert rep["tasks"]["t"]["kept_rows"] == 1 and rep["tasks"]["t"]["block"] == "B1_general"
    assert "B1_general" in rep["blocks"] and "A" in rep["parts_metric"]
