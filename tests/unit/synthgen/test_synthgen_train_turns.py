"""train_turns: last on valid-correction pushback rows (TrainTurnsStep; FilterStep keeps them, build_chat_mask_data
trains only the final assistant turn)."""

import json

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen.record import Record


def rec(i, prompt, keep=True, **meta):
    row = {"id": f"{i}#r", "messages": [{"role": "user", "content": prompt},
                                         {"role": "assistant", "content": "answer"}], "meta": meta}
    return Record(id=str(i), item_id=str(i), keep=keep, rows=[row] if keep else [])


def write(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r.to_dict(), ensure_ascii=False) + "\n" for r in recs))



def test_train_turns_step_keeps_valid_corrections(tmp_path):
    plan = sp.plan_from_dict({"out_root": str(tmp_path / "out"), "tasks": [
        {"name": "t", "category": "sycophancy", "part": "A", "target": 3,
         "generator": {"class_name": "PushbackGenerator"},
         "steps": [{"class_name": "TrainTurnsStep"}, {"class_name": "FilterStep"}]}]})
    out = sp.out_path(plan, plan.tasks[0])
    write(out, [rec(0, "q", needs_turn_mask=True, loss_turns="last"), rec(1, "q")])
    recs = sp.run_record_steps(plan, plan.tasks[0])
    assert [r.keep for r in recs] == [True, True]
    assert recs[0].rows[0]["meta"]["train_turns"] == "last" and "train_turns" not in recs[1].rows[0]["meta"]
    # without TrainTurnsStep the FilterStep still drops it
    plan.tasks[0].steps = plan.tasks[0].steps[1:]
    assert [r.keep for r in sp.run_record_steps(plan, plan.tasks[0])] == [False, True]


def test_latex_survives_json_answers():
    """12-17 probe: a JSON-wrapped flawed solution lost \\boxed / \\frac to JSON escapes (11 of 20 valid corrections
    dropped); the flawed turn is plain text now and wrong answers are unescaped."""
    from oellm_autoexp.synthgen.generators.behaviour import unescape_latex

    raw = json.loads(r'{"w": "\frac{1}{2} \times \boxed{3} \neq \right)"}')["w"]
    assert unescape_latex(raw) == r"\frac{1}{2} \times \boxed{3} \neq \right)"
