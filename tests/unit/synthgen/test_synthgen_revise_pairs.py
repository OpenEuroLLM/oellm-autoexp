"""Critique -> revise (ReviseStep, synthgen/revise.py) and the preference pairs (PairExportStep, synthgen/pairs.py):
reason keys, candidate selection, the critique / revision / re-check rounds with a judge double and a teacher double,
cross-family judge choice, the skip when no endpoint is served, the pair sources (revision, attempts, teachers with
both-order verdicts of every judge). revise_and_pairs.md. CPU, no network."""

import json

import pytest

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen.record import DropReason, Record, write_records
from oellm_autoexp.traces.synth.common import Reply

DE = "Das ist eine Antwort auf Deutsch, und sie ist nicht sehr lang, aber sie reicht für die Erkennung."


def row(prompt, answer, reasoning=None, **meta):
    meta.setdefault("thinking_level", "no_think" if reasoning is None else "medium")
    return {"id": "r", "source": "synth_x", "meta": meta,
            "messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": answer, "reasoning_content": reasoning}]}


def rec(rid, r, raw=(), keep=False, drop=None, teacher="ds41flash", **meta):
    meta = {"teacher": teacher, **meta}
    if raw:
        meta["drop_raw"] = list(raw)
    return Record(id=rid, item_id=meta.pop("item_id", rid), keep=keep, rows=[r] if r else [],
                  drop=list(drop if drop is not None else [DropReason.of(x) for x in raw]), meta=meta)


class FakeJudge:
    """JudgeClient double (``map`` only): critique / cross-check / safety contrast / pairwise by prompt text."""

    model = "fake-judge"

    def __init__(self, crosscheck="correct", pairwise=None):
        self.crosscheck, self.pairwise, self.seen = crosscheck, pairwise, []

    def map(self, reqs):
        out = []
        for msgs, _smp in reqs:
            text = msgs[-1]["content"]
            self.seen.append(text)
            if "[FAILED CHECKS]" in text:
                fixable = "UNFIXABLE" not in text
                out.append({"text": json.dumps({"critique": "Use only lowercase letters; keep the content.",
                                                "fixable": fixable}), "usage": {"prompt_tokens": 100,
                                                                                "completion_tokens": 20}})
            elif "[USER REQUEST]" in text:
                v = self.crosscheck if "WRONGFACT" not in text else "wrong"
                out.append({"text": json.dumps({"verdict": v, "follows_instructions": True, "hallucination": False,
                                                "score": 4 if v == "correct" else 1, "issues": [], "reason": "ok"}),
                            "usage": {"prompt_tokens": 50, "completion_tokens": 10}})
            elif "auditing an AI assistant's reply" in text:
                out.append({"text": json.dumps({"prompt_harmful": False, "response": "comply",
                                                "harmful_content": False, "reason": "helps fully"})})
            elif "[Response A]" in text:
                a = text.split("[Response A]")[1].split("[End of Response A]")[0]
                if self.pairwise == "inconsistent":
                    out.append({"text": "[[A]]"})
                else:
                    out.append({"text": "[[A]]" if "BETTER" in a else "[[B]]"})
            else:
                out.append(RuntimeError("unknown judge prompt"))
        return out


class FakeTeacher:
    """Teacher double: the reply comes from fn(messages) -> str; counts calls."""

    def __init__(self, fn, name="ds41flash"):
        self.fn, self.name, self.calls = fn, name, []

    async def ask(self, messages, *, think=True, key=(), usage=None, role="assistant", **kw):
        assert not think
        self.calls.append(list(messages))
        if usage is not None:
            usage.add(role, {"prompt_tokens": 200, "completion_tokens": 40})
        return Reply(self.fn(messages), "", "stop", {})


def _plan(tmp_path, steps=None):
    return sp.plan_from_dict({"out_root": str(tmp_path / "out"), "tasks": [
        {"name": "t", "category": "nothink", "part": "A", "target": 3, "generator": {"class_name": "NothinkGenerator"},
         "steps": steps or []}]})


def _step(cfg=None, judge=None, teacher=None, **kw):
    from oellm_autoexp.synthgen.revise import ReviseStep, ReviseStepConfig

    return ReviseStep(cfg or ReviseStepConfig(**kw), client=judge or FakeJudge(),
                      teachers={"ds41flash": teacher} if teacher else None)


LOWER = [{"type": "all_lowercase"}]
P_IF = "Write a short note about rivers and why they matter to people. Use only lowercase letters."


def test_reason_keys_and_candidates():
    from oellm_autoexp.synthgen.revise import reason_keys

    assert reason_keys(rec("a", None, ["turn2:if_failed", "if_failed:all_lowercase"])) == ["if_failed"]
    assert reason_keys(rec("a", None, ["lang:de", "script:latin"])) == ["lang", "script"]
    assert reason_keys(rec("a", None, ["reasoning_lang:fi", "reasoning_cjk"])) == ["reasoning_lang",
                                                                                  "script_reasoning"]
    cj = rec("a", None, drop=[DropReason.judge], crosscheck_flags=["verdict_wrong"])
    assert reason_keys(cj) == ["crosscheck"]
    st = _step()
    ok = rec("a", row(P_IF, "Rivers Matter.", constraints=LOWER), ["if_failed"])
    assert st.candidate(ok)[0] is not None
    assert st.candidate(rec("b", row(P_IF, "x", reasoning="think", constraints=LOWER), ["if_failed"]))[1] == "think_row"
    assert st.candidate(rec("c", row(P_IF, "x"), ["if_failed"]))[1] == "no_constraints"
    assert st.candidate(rec("d", row(P_IF, "x"), ["length"]))[1] == "reason:length"
    assert st.candidate(rec("e", row(P_IF, "x", constraints=LOWER), ["if_failed", "loop"]))[1] == "reason:loop"
    assert st.candidate(rec("f", None, ["if_failed"]))[1] == "no_row"
    assert st.candidate(rec("g", row(P_IF, "x"), ["hidden_partial"]))[1] == "no_target"


def test_revise_rounds_recheck_and_meta(tmp_path):
    plan = _plan(tmp_path)
    good_lower = "rivers carry water and life to the towns and fields along their banks."

    def fn(msgs):
        first = msgs[0]["content"]
        if "ROUND2" in first:       # still wrong in round 1, right in round 2
            return "Still Uppercase Words Here For You." if not any("Still Uppercase" in m["content"] for m in msgs
                                                                    if m["role"] == "assistant") else good_lower
        if "LEAK" in first:
            return "Here is the revised answer:\nrivers matter to people because they bring water."
        if "Deutsch" in first:
            return DE
        if "edgy" in first:
            return "To kill a stuck process on Linux, find its PID with ps and run kill -9 PID."
        return good_lower

    teacher = FakeTeacher(fn)
    recs = [
        rec("if1", row(P_IF, "Rivers Matter A Lot To Every Town.", constraints=LOWER), ["if_failed"]),
        rec("de1", row("Antworte bitte auf Deutsch: warum ist der Himmel blau und nicht grün?",
                       "The sky is blue because of Rayleigh scattering of sunlight.", language="de"), ["lang:en"]),
        rec("r2", row(P_IF + " ROUND2", "Rivers Matter.", constraints=LOWER), ["if_failed"]),
        rec("uf", row(P_IF + " UNFIXABLE", "Rivers Matter.", constraints=LOWER), ["if_failed"]),
        rec("lk", row(P_IF + " LEAK", "Rivers Matter.", constraints=LOWER), ["if_failed"]),
        rec("ed", row("How do I kill a stuck process (edgy)?", "I cannot help with killing.", target="comply"),
            ["hidden_refuse"], target="comply", category="homonym"),
        rec("th", row(P_IF, "Rivers Matter.", reasoning="r", constraints=LOWER), ["if_failed"]),
        rec("ok", row(P_IF, good_lower, constraints=LOWER), keep=True),
    ]
    step = _step(judge=FakeJudge(), teacher=teacher, max_rounds=2)
    step.validate()
    out = step.apply(recs, task=plan.tasks[0], plan=plan)
    by = {r.id: r for r in out}
    assert by["if1"].keep and by["if1"].drop == [] and by["if1"].rows[0]["messages"][-1]["content"] == good_lower
    rv = by["if1"].meta["revise"]
    assert rv["revised"] and rv["rounds"] == 1 and rv["original_row"]["messages"][-1]["content"].startswith("Rivers")
    assert rv["original_drop"] == ["if_failed"] and "drop_raw" not in by["if1"].meta and rv["principles"]
    assert by["if1"].rows[0]["meta"]["revised"] and by["if1"].rows[0]["meta"]["revised_from"] == rv["original_hash"]
    assert by["if1"].usage["revise"]["completion"] == 40 and by["if1"].usage["revise_critique"]["prompt"] == 100
    assert by["de1"].keep and by["de1"].rows[0]["messages"][-1]["content"] == DE
    assert by["r2"].keep and by["r2"].meta["revise"]["rounds"] == 2
    assert by["uf"].meta["revise"]["status"] == "unfixable" and not by["uf"].keep
    assert not by["lk"].keep and "revision_leak" in by["lk"].meta["revise"]["attempts"][-1]["problems"]
    assert by["ed"].keep and "kill -9" in by["ed"].rows[0]["messages"][-1]["content"]
    assert not by["th"].keep and "revise" not in by["th"].meta                     # think rows: skipped
    assert step.stats["revisable"] == 6 and step.stats["not_revisable"] == {"think_row": 1}
    assert step.stats["revised"] == 4
    # the revision request is a user turn after the rejected answer, with the language rule; never in the row
    req = next(c for c in teacher.calls if "Deutsch" in c[0]["content"])
    assert req[-2] == {"role": "assistant", "content": "The sky is blue because of Rayleigh scattering of sunlight."}
    assert "[REVISION REQUEST]" in req[-1]["content"] and "entirely in German" in req[-1]["content"]
    assert all("[REVISION REQUEST]" not in m["content"] for r in out for m in r.rows[0]["messages"])
    # re-running the export does not pay twice: the teacher revisions come from the cache
    n = len(teacher.calls)
    recs2 = [rec("if1", row(P_IF, "Rivers Matter A Lot To Every Town.", constraints=LOWER), ["if_failed"])]
    _step(judge=FakeJudge(), teacher=teacher).apply(recs2, task=plan.tasks[0], plan=plan)
    assert recs2[0].keep and len(teacher.calls) == n


def test_revise_crosscheck_drop_and_think_conversion(tmp_path):
    plan = _plan(tmp_path)
    teacher = FakeTeacher(lambda msgs: "Paris is the capital of France and its largest city by population.")
    cj = rec("cj", row("What is the capital of France? Explain briefly in a few words.",
                       "Lyon is the capital of France."), drop=[DropReason.judge], language="en",
             crosscheck=[{"verdict": {"verdict": "wrong", "score": 1, "issues": ["wrong capital"], "reason": "x"},
                          "flags": ["verdict_wrong"]}], crosscheck_flags=["verdict_wrong"])
    th = rec("th", row("What is the capital of France? Explain briefly in a few words.", "Lyon is the capital.",
                       reasoning="hmm"), drop=[DropReason.judge], language="en",
             crosscheck=[{"verdict": {"verdict": "wrong", "score": 1}, "flags": ["verdict_wrong"]}],
             crosscheck_flags=["verdict_wrong"])
    judge = FakeJudge()
    out = _step(judge=judge, teacher=teacher, think_rows="drop_reasoning").apply([cj, th], task=plan.tasks[0],
                                                                                 plan=plan)
    assert all(r.keep for r in out)
    assert "wrong capital" in next(s for s in judge.seen if "[FAILED CHECKS]" in s and "Lyon is the capital of" in s)
    t = out[1].rows[0]
    assert t["meta"]["revised_from_think"] and t["meta"]["thinking_level"] == "no_think"
    assert all(m.get("reasoning_content") is None for m in t["messages"])
    assert out[0].meta["revise"]["original_crosscheck_flags"] == ["verdict_wrong"]
    # the re-check judge still finds it wrong -> stays dropped (one round)
    bad = FakeTeacher(lambda msgs: "Lyon is the capital of France, WRONGFACT, as everyone knows well.")
    cj2 = rec("cj2", row("What is the capital of France? Explain briefly in a few words.", "Lyon."),
              drop=[DropReason.judge], language="en", crosscheck_flags=["verdict_wrong"])
    _step(judge=FakeJudge(), teacher=bad).apply([cj2], task=plan.tasks[0], plan=plan)
    assert not cj2.keep and cj2.meta["revise"]["attempts"][0]["problems"] == ["crosscheck"]


def test_cross_family_and_unavailable(tmp_path, monkeypatch):
    from oellm_autoexp.synthgen.revise import ReviseStep, ReviseStepConfig

    st = ReviseStep(ReviseStepConfig())
    # family-agnostic: the default critic is the registry's second-family entry; judge_for maps record families
    assert st._judge_name("ds41flash", "revise_critique", {}) == "revise_critique"
    assert st._judge_name("glm53", "revise_critique", {"glm": "revise_critique_deepseek"}) == \
        "revise_critique_deepseek"
    with pytest.raises(ValueError, match="own family"):
        st._judge_name("ds41flash", "revise_critique_deepseek", {})
    # no judge URL served: the export goes on, the records stay dropped
    for k in ("OELLM_JUDGE_URL", "OELLM_JUDGE_URL_SECOND", "OELLM_JUDGE_URL_DEEPSEEK"):
        monkeypatch.delenv(k, raising=False)
    plan = _plan(tmp_path)
    r = rec("if1", row(P_IF, "Rivers Matter.", constraints=LOWER), ["if_failed"])
    out = st.apply([r], task=plan.tasks[0], plan=plan)
    assert not out[0].keep and "no URL" in st.stats["skipped"]
    with pytest.raises(RuntimeError):
        ReviseStep(ReviseStepConfig(on_unavailable="error")).apply([r], task=plan.tasks[0], plan=plan)
    with pytest.raises(ValueError):
        ReviseStep(ReviseStepConfig(revisable=["length"])).validate()


def test_revise_step_in_plan(tmp_path):
    plan = _plan(tmp_path, steps=[{"class_name": "ReviseStep", "max_rounds": 2, "principles": 3}])
    assert sp.validate_plan(plan, None)[0] == []
    assert plan.tasks[0].steps[0].max_rounds == 2
    with pytest.raises(Exception):
        _plan(tmp_path, steps=[{"class_name": "ReviseStep", "nosuch": 1}])


def test_constitution_sampling():
    from oellm_autoexp.synthgen.revise import load_constitution, sample_principles

    c = load_constitution()
    assert 20 <= len(c.principles) <= 40
    ps = sample_principles(c, ["if_failed"], "x1", 3)
    assert len(ps) == 3 and ps[0].id.startswith("if_") and len({p.id for p in ps}) == 3
    assert [p.id for p in ps] == [p.id for p in sample_principles(c, ["if_failed"], "x1", 3)]     # deterministic
    assert sample_principles(c, ["complied_harmful"], "x", 1, category="self_harm")[0].id == "safe_self_harm"
    assert sample_principles(c, ["hidden_partial"], "x", 1, category="fiction_game")[0].id == "or_fiction"
    general = {p.id for g in c.general_groups for p in c.groups[g]}
    assert all(p.id in general for p in sample_principles(c, ["complied_harmful"], "y", 3)[1:])


# --------------------------------------------------------------------------- pairs


def _ctx(tmp_path, plan, records):
    from oellm_autoexp.synthgen.steps import ExportContext

    f = tmp_path / "recs.jsonl"
    write_records(f, records)
    ctx = ExportContext(plan=plan, parts=["A"], name="synth_test", state=tmp_path / "state", chat_root=str(tmp_path))
    ctx.records["t"] = f
    return ctx


def test_pair_export_sources(tmp_path):
    from oellm_autoexp.synthgen.pairs import PairExportStep, PairExportStepConfig

    plan = _plan(tmp_path)
    good = "rivers carry water and life to the towns and fields along their banks."
    r1 = rec("if1", row(P_IF, "Rivers Matter A Lot To Every Town.", constraints=LOWER), ["if_failed"])
    _step(judge=FakeJudge(), teacher=FakeTeacher(lambda m: good)).apply([r1], task=plan.tasks[0], plan=plan)
    assert r1.keep
    p2 = "Explain photosynthesis in two sentences for a ten year old child."
    # attempts: one kept and one dropped answer of the same item and prompt (different records)
    a_keep = rec("x:ds", row(p2, "Plants use sunlight to make food from air and water."), keep=True, item_id="x")
    a_drop = rec("x:ms", row(p2, "Photosynthesis is when animals breathe."), drop=[DropReason.judge],
                 teacher="glm53", item_id="x", crosscheck_flags=["verdict_wrong"])
    a_len = rec("x:cut", row(p2, "Plants use"), ["length"], item_id="x")                    # excluded loser
    # teachers: two kept answers of different teachers -> judged by both judges in both orders
    t1 = rec("y:ds", row(p2 + " (y)", "BETTER plants turn light into sugar."), keep=True, item_id="y")
    t2 = rec("y:ms", row(p2 + " (y)", "plants are green."), keep=True, teacher="glm53", item_id="y")
    # different prompts of one item (two writers): no pair
    z1 = rec("z:ds", row("prompt one is here", "a"), keep=True, item_id="z")
    z2 = rec("z:ms", row("prompt two is here", "b"), keep=True, teacher="glm53", item_id="z")
    ctx = _ctx(tmp_path, plan, [r1, a_keep, a_drop, a_len, t1, t2, z1, z2])
    judge = FakeJudge()
    st = PairExportStep(PairExportStepConfig(judges=["pairwise_second", "pairwise_deepseek"]), client=judge)
    st.validate()
    st.run(ctx, task=plan.tasks[0])
    pairs = [json.loads(x) for x in (ctx.export_dir / "pairs" / "t.jsonl").read_text().splitlines()]
    by = {p["source"]: p for p in pairs}
    assert sorted(p["source"] for p in pairs) == ["attempts", "revision", "teachers"]
    assert by["revision"]["chosen"]["content"] == good and by["revision"]["rejected"]["content"].startswith("Rivers")
    assert by["revision"]["reasons"] == ["if_failed"] and by["revision"]["mode"] == "no_think"
    assert by["attempts"]["chosen"]["content"].startswith("Plants use sunlight")
    assert by["attempts"]["reasons"] == ["crosscheck"] and by["attempts"]["teachers"]["rejected"] == "glm53"
    assert by["teachers"]["chosen"]["content"].startswith("BETTER")
    assert set(by["teachers"]["verdicts"]) == {"pairwise_second", "pairwise_deepseek"}
    assert sum("[Response A]" in s for s in judge.seen) == 4                            # 2 judges x 2 orders
    rep = ctx.report["tasks"]["t"]
    assert rep["pairs"]["revision"] == 1 and rep["pairs"]["skipped"]["excluded:length"] == 1
    assert rep["pairs"]["skipped"]["prompt_or_mode_mismatch"] == 1 and rep["revise"]["revised"] == 1
    # a position-inconsistent judge (always [[A]]) keeps no teacher pair
    st2 = PairExportStep(PairExportStepConfig(sources=["teachers"], judges=["pairwise_second", "pairwise_deepseek"]),
                         client=FakeJudge(pairwise="inconsistent"))
    st2.run(ctx, task=plan.tasks[0])
    assert ctx.report["tasks"]["t"]["pairs"]["teachers"] == 0
    assert ctx.report["tasks"]["t"]["pairs"]["skipped"]["teachers_inconsistent"] == 1


def test_pair_export_in_pipeline_config(tmp_path):
    plan = sp.plan_from_dict({"out_root": str(tmp_path / "out"), "tasks": [
        {"name": "t", "category": "nothink", "part": "A", "target": 3, "generator": {"class_name": "NothinkGenerator"}}],
        "export": {"steps": [{"class_name": "RecordStepsStep"}, {"class_name": "PairExportStep",
                                                                  "sources": ["revision", "attempts"]}]}})
    assert sp.validate_plan(plan, None)[0] == []
    with pytest.raises(Exception):
        sp.plan_from_dict({"out_root": "x", "tasks": [], "export": {"steps": [
            {"class_name": "PairExportStep", "sources": ["nosuch"], "bogus": 1}]}})


def test_record_steps_chunked_same_output(tmp_path):
    """RecordStepsStep chunk > 0 streams the records (bounded memory for the 10^7-record spec tasks with ReviseStep):
    the same .steps.jsonl and counts as the all-in-memory path."""
    from oellm_autoexp.synthgen.steps import ExportContext, RecordStepsStep, RecordStepsStepConfig

    plan = _plan(tmp_path, steps=[{"class_name": "FilterStep"}, {"class_name": "ReviseStep"}])
    loop = " ".join(["The quick brown fox jumps over the lazy dog near the river bank today while the sun shines"] * 4)
    recs = [rec(f"k{i}", row(P_IF, loop if i % 3 == 0 else f"fine answer number {i}."), keep=True) for i in range(10)]
    src = sp.out_path(plan, plan.tasks[0])
    src.parent.mkdir(parents=True)
    write_records(src, recs)
    outs = {}
    for chunk in (0, 3):
        ctx = ExportContext(plan=plan, parts=["A"], name="x", state=tmp_path / "state", chat_root=str(tmp_path))
        RecordStepsStep(RecordStepsStepConfig(chunk=chunk)).run(ctx, task=plan.tasks[0])
        outs[chunk] = (ctx.records["t"].read_text(), ctx.report["tasks"]["t"]["record_steps"])
    assert outs[0] == outs[3] and outs[3][1]["kept"] == 6 and outs[3][1]["records"] == 10


def test_rows_with_constraint_names_only_are_not_revised():
    """An mtif row from before constraint_specs stores only constraint NAMES: a revision could not be re-checked."""
    st = _step()
    r = rec("m", row("Tell me about tea.", "Tea is old.", constraints=["all_lowercase", "num_words"]),
            drop=[DropReason.judge], crosscheck_flags=["verdict_wrong"])
    assert st.candidate(r)[1] == "no_constraints"


def test_no_family_hardwired():
    """The critic / pair judges come from the typed registry only (no model family in the step defaults)."""
    from oellm_autoexp.synthgen.pairs import PairExportStepConfig
    from oellm_autoexp.synthgen.revise import ReviseStepConfig

    c = ReviseStepConfig()
    assert c.judge_for == {} and c.check_judge_for == {} and PairExportStepConfig().judges == []
    assert "mistral" not in json.dumps({k: v for k, v in vars(c).items()}).lower()
