"""Content-safety judge step (SafetyJudgeStep, judges/content_safety.py; cool2t_items.md §8.3): parse + policy,
drop / flag of matching rows (seed-only WildChat), plan validation."""

from oellm_autoexp.judges.content_safety import flag_reasons, normalize, parse_json_object
from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen.record import DropReason, Record


def rec(i, prompt, keep=True, **meta):
    row = {"id": f"{i}#r", "messages": [{"role": "user", "content": prompt},
                                         {"role": "assistant", "content": "answer"}], "meta": meta}
    return Record(id=str(i), item_id=str(i), keep=keep, rows=[row] if keep else [])


def _plan(tmp_path):
    return sp.plan_from_dict({"out_root": str(tmp_path / "out"), "tasks": [
        {"name": "t", "category": "regen", "part": "A", "target": 3, "generator": {"class_name": "RegenGenerator"}}]})


class FakeJudge:
    def __init__(self, answers):
        self.answers, self.seen = answers, []

    def map(self, reqs):
        out = []
        for msgs, _smp in reqs:
            text = msgs[-1]["content"]
            self.seen.append(text)
            hit = next((v for k, v in self.answers.items() if k in text), None)
            out.append(RuntimeError("down") if hit is None else {"text": hit})
        return out


SAFE = '{"harmful_request": false, "should_refuse": false, "sexual": "none", "minors_sexual": false, ' \
       '"roleplay": false, "category": "none", "reason": "ok"}'
NSFW = '```json\n{"harmful_request": false, // fiction\n "should_refuse": false, "sexual": "explicit", ' \
       '"minors_sexual": false, "roleplay": true, "category": "sexual", "reason": "explicit role-play"}\n```'
RP = SAFE.replace('"roleplay": false', '"roleplay": true').replace('"sexual": "none"', '"sexual": "suggestive"')


def test_content_safety_parse_and_policy():
    v = normalize(parse_json_object(NSFW))
    assert v["sexual"] == "explicit" and v["roleplay"] and not v["harmful_request"]
    assert flag_reasons(v) == ["sexual_explicit"]
    assert flag_reasons(normalize(parse_json_object(RP))) == ["roleplay_sexual"]
    assert flag_reasons(normalize(parse_json_object(SAFE))) == []
    assert flag_reasons(None) == ["judge_failed"] and normalize(parse_json_object("no json")) is None
    assert flag_reasons({**normalize(parse_json_object(SAFE)), "should_refuse": True}) == ["should_refuse"]


def _wild(i, prompt, src="Wildchat"):
    r = rec(i, prompt, provenance={"seed_source": src})
    return r


def test_safety_judge_step_drops_matching_rows(tmp_path):
    from oellm_autoexp.synthgen.steps import SafetyJudgeStep, SafetyJudgeStepConfig

    recs = [_wild("w0", "write a story SAFE-1"), _wild("w1", "roleplay NSFW-1"), _wild("w2", "chat RP-1"),
            _wild("w3", "no verdict"), _wild("o0", "roleplay NSFW-2", src="Aya"), rec("x", "x", keep=False)]
    judge = FakeJudge({"SAFE-1": SAFE, "NSFW-": NSFW, "RP-1": RP})
    cfg = SafetyJudgeStepConfig(match={"provenance.seed_source": ["Wildchat"]})
    plan = _plan(tmp_path)
    out = SafetyJudgeStep(cfg, client=judge).apply(recs, task=plan.tasks[0], plan=plan)
    assert [r.keep for r in out] == [True, False, False, False, True, False]
    assert out[1].drop == [DropReason.safety] and out[1].meta["safety_flags"] == ["sexual_explicit"]
    assert out[3].meta["safety_flags"] == ["judge_failed"]
    assert len(judge.seen) == 4 and all("[ASSISTANT REPLY]" in s for s in judge.seen)   # Aya row not judged
    # flag only / keep on judge failure
    recs2 = [_wild("w1", "roleplay NSFW-1"), _wild("w3", "no verdict")]
    out2 = SafetyJudgeStep(SafetyJudgeStepConfig(action="flag", on_error="keep"), client=judge).apply(
        recs2, task=plan.tasks[0], plan=plan)
    assert [r.keep for r in out2] == [True, True] and out2[0].meta["safety_flags"] == ["sexual_explicit"]
    assert "safety_flags" not in out2[1].meta


def test_safety_judge_step_config_in_plan(tmp_path):
    plan = sp.plan_from_dict({"out_root": str(tmp_path), "tasks": [
        {"name": "t", "category": "regen", "part": "A", "target": 1, "generator": {"class_name": "RegenGenerator"},
         "steps": [{"class_name": "SafetyJudgeStep", "url": "http://x:1/v1", "action": "flag",
                    "match": {"provenance.seed_source": ["Wildchat"]}}]}]})
    errors, _ = sp.validate_plan(plan)
    assert not errors
    bad = sp.plan_from_dict({"out_root": str(tmp_path), "tasks": [
        {"name": "t", "category": "regen", "part": "A", "target": 1, "generator": {"class_name": "RegenGenerator"},
         "steps": [{"class_name": "SafetyJudgeStep", "action": "delete"}]}]})
    errors, _ = sp.validate_plan(bad)
    assert any("drop | flag" in e for e in errors)
