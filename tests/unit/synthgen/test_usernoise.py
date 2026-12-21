"""User-turn typo noise in synthgen (usernoise.py): gate / severity, export-time NoiseStep (chat rows, IF rows, tool
traces), skips, the misread judge step, the typed task field and the v1 tool-record view."""

from __future__ import annotations

import json
import types

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen import usernoise as un
from oellm_autoexp.synthgen.record import Record, tool_record_v0

TASK = types.SimpleNamespace(name="t")
PROMPT = ("Hi there, could you please explain how the water cycle works and why clouds form over mountains? "
          "I am preparing a short lesson for my class tomorrow and would like a clear, simple explanation.")
ANSWER = "The water cycle moves water between the ocean, the air and the land. Clouds form when air rises."


def _rec(i, prompt=PROMPT, meta=None, rmeta=None):
    return Record(id=f"r{i}", keep=True, meta=dict(meta or {}), rows=[{
        "id": f"r{i}#x", "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": ANSWER}],
        "meta": dict(rmeta or {"language": "en"})}])


def _step(**kw):
    cfg = un.NoiseStepConfig(noise=un.UserNoiseConfig(enabled=True, **kw))
    return un.NoiseStep(cfg)


def test_gate_share_and_determinism():
    cfg = un.UserNoiseConfig(enabled=True, share=0.3)
    sev = [un.gate(cfg, f"k{i}") for i in range(2000)]
    share = sum(s is not None for s in sev) / 2000
    assert 0.25 < share < 0.35 and sev == [un.gate(cfg, f"k{i}") for i in range(2000)]
    assert un.gate(un.UserNoiseConfig(), "k1") is None                      # disabled by default
    assert un.gate(un.UserNoiseConfig(enabled=True, share=1.0, langs=["de"]), "k1", "en") is None


def test_noise_step_chat_rows():
    recs = [_rec(i) for i in range(60)]
    out = _step(share=1.0).apply(recs, task=TASK, plan=None)
    changed = [r for r in out if r.rows[0]["messages"][0]["content"] != PROMPT]
    assert len(changed) >= 50
    r = changed[0]
    um = r.rows[0]["meta"]["user_noise"]
    assert um["stage"] == "export" and um["severity"] in ("light", "medium", "heavy") and um["clean"] == {"0": PROMPT}
    from oellm_autoexp.synthgen.neardup import record_prompt

    assert record_prompt(r.to_dict()) == PROMPT                                 # near-dup on the clean prompt
    assert r.rows[0]["messages"][1]["content"] == ANSWER                      # assistant untouched
    # deterministic
    again = _step(share=1.0).apply([_rec(i) for i in range(60)], task=TASK, plan=None)
    assert [x.rows[0]["messages"][0]["content"] for x in again] == [x.rows[0]["messages"][0]["content"] for x in out]


def test_noise_step_protects_constraints_and_quotes():
    prompt = PROMPT + "\n\nInclude the keyword journey in your answer. End your answer with the exact phrase " \
                      "\"Let me know if you have questions.\" and nothing after it."
    cons = [{"type": "keywords_include", "keywords": ["journey"]},
            {"type": "end_phrase", "phrase": "Let me know if you have questions."}]
    out = _step(share=1.0, severity={"heavy": 1.0}).apply(
        [_rec(i, prompt, rmeta={"language": "en", "constraints": cons}) for i in range(40)], task=TASK, plan=None)
    for r in out:
        u = r.rows[0]["messages"][0]["content"]
        assert "journey" in u and "\"Let me know if you have questions.\"" in u


def test_noise_step_skips():
    # a constraint that re-reads the prompt, a proofreading spec task, an already noised chat row
    a = _rec(1, rmeta={"language": "en", "constraints": [{"type": "repeat_prompt", "prompt": PROMPT}]})
    b = _rec(2, meta={"spec": {"task": "proofread"}})
    c = _rec(3, rmeta={"language": "en"}, meta={"noise": {"applied": True}})
    d = _rec(4, prompt="ok thanks")                                           # too short
    out = _step(share=1.0).apply([a, b, c, d], task=TASK, plan=None)
    assert all(r.rows[0]["messages"][0]["content"] in (PROMPT, "ok thanks") for r in out)


def test_answer_quotes_are_protected():
    prompt = "Please rewrite this sentence in a formal register: the quarterly sales numbers went through the roof."
    answer = "Formal: The quarterly sales numbers went through the roof is informal; better: sales rose sharply."
    spans = un.shared_ngrams(prompt, answer, 4)
    assert spans and "quarterly sales numbers went through the roof" in spans[0]


def test_noise_step_tool_trace_and_v0_view():
    conv = [{"role": "system", "content": "You are a tool assistant."},
            {"role": "user", "content": PROMPT + " Put the final answer in <answer></answer>."},
            {"role": "assistant", "content": "<think>\nok\n</think>\n\nDone. <answer>42</answer>"}]
    v0 = {"id": "x:fake:0", "item_id": "x", "generator": "sess_data", "keep": True, "conversation": conv, "tools": [],
          "verify": {"ok": True}, "usage": {}, "meta": {"kind": "sess_data"}}
    rec = Record.from_dict(v0)
    out = _step(share=1.0, severity={"heavy": 1.0}).apply([rec], task=TASK, plan=None)[0]
    noisy = out.meta["trace"]["conversation"]
    assert noisy[0] == conv[0] and noisy[2] == conv[2] and noisy[1]["content"] != conv[1]["content"]
    assert "<answer></answer>" in noisy[1]["content"] and out.meta["user_noise"]["stage"] == "export"
    back = tool_record_v0(json.loads(json.dumps(out.to_dict())))
    assert back["conversation"] == noisy and back["keep"] and back["generator"] == "sess_data"
    assert "trace" not in back["meta"] and back["meta"]["user_noise"]
    assert tool_record_v0(v0) == v0                                           # a v0 record passes unchanged


def test_generation_helpers():
    cfg = un.UserNoiseConfig(enabled=True, share=1.0, severity={"medium": 1.0})
    text, meta = un.noise_user_text(cfg, PROMPT, key="item1")
    assert meta is not None and text != PROMPT and meta["clean"] == {"0": PROMPT} and meta["stage"] == "generation"
    acc = un.merge_meta(None, meta)
    acc = un.merge_meta(acc, {"severity": "medium", "lang": "en", "ops": {"letter": 2}, "turns": [1],
                              "clean": {"1": "x"}, "stage": "generation"})
    assert acc["turns"] == [0, 1] and acc["clean"]["1"] == "x"
    assert un.noise_user_text(un.UserNoiseConfig(), PROMPT, key="item1") == (PROMPT, None)


class _FakeJudge:
    def __init__(self, misread):
        self.misread = misread
        self.calls = 0

    def map(self, reqs):
        self.calls += len(reqs)
        return [{"text": json.dumps({"misread": self.misread, "same_request": not self.misread, "reason": "x"})}
                for _ in reqs]


def test_misread_check_step():
    def rec(i, sev):
        return _rec(i, "cna u explain teh water cycle", rmeta={"language": "en", "user_noise": {
            "stage": "generation", "severity": sev, "clean": {"0": "can you explain the water cycle"}}})

    judge = _FakeJudge(misread=True)
    st = un.MisreadCheckStep(un.MisreadCheckStepConfig(), client=judge)
    out = st.apply([rec(1, "heavy"), rec(2, "light"), _rec(3)], task=TASK, plan=None)
    assert judge.calls == 1 and [r.keep for r in out] == [False, True, True]
    assert out[0].meta["misread_check"]["misread"] is True
    ok = un.MisreadCheckStep(un.MisreadCheckStepConfig(), client=_FakeJudge(False)).apply(
        [rec(4, "medium")], task=TASK, plan=None)
    assert ok[0].keep
    assert un.parse_misread("no json") is None


def test_plan_parses_user_noise_and_steps(tmp_path):
    d = {"seed": 1, "out_root": str(tmp_path), "sources": {}, "tasks": [
        {"name": "t", "category": "general", "part": "P", "target": 1,
         "generator": {"class_name": "PremiseGenerator"},
         "user_noise": {"enabled": True, "share": 0.5, "severity": {"light": 1.0}},
         "steps": [{"class_name": "NoiseStep", "noise": {"share": 0.2}}, {"class_name": "MisreadCheckStep"}]}]}
    plan = sp.plan_from_dict(d)
    t = plan.tasks[0]
    assert t.user_noise.enabled and t.user_noise.share == 0.5
    assert t.steps[0].noise.share == 0.2


def test_generation_time_noise_in_a_native_generator(tmp_path, fake_server):
    """PremiseGenerator with task user_noise: the teacher gets the typo'd question, the clean one stays in meta."""
    from synthgen_helpers import behaviour_policy, write_client_config

    _srv, url = fake_server(behaviour_policy())
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = sp.plan_from_dict({
        "seed": 3, "out_root": str(tmp_path / "out"), "client_config": str(cc), "sources": {},
        "tasks": [{"name": "t", "category": "sycophancy", "part": "P", "target": 4, "export": False,
                   "user_noise": {"enabled": True, "share": 1.0, "severity": {"heavy": 1.0}},
                   "generator": {"class_name": "PremiseGenerator", "teacher": "fake", "true_ratio": 0.0}}]})
    recs = sp.run_task(plan, plan.tasks[0], n=4, concurrency=2)
    noised = [r for r in recs if r["meta"].get("user_noise")]
    assert noised
    for r in noised:
        un_ = r["meta"]["user_noise"]
        assert un_["stage"] == "generation" and un_["clean"]["0"] == r["meta"]["question"]
        if r["rows"]:
            assert r["rows"][0]["messages"][0]["content"] == un_["sent"]["0"] != r["meta"]["question"]
    from oellm_autoexp.synthgen.record import Record

    verified = un.NoiseVerifyStep(un.NoiseVerifyConfig(action="flag")).apply(
        [Record.from_dict(r) for r in recs], task=TASK, plan=None)
    with_noise = [r for r in verified if r.keep and r.meta.get("user_noise")]
    assert with_noise and all(r.meta["noise_verify"]["ok"] for r in with_noise)


def test_clean_turn_keeps_appended_text():
    un_ = {"clean": {"0": "can you explain the water cycle"}, "sent": {"0": "cna u explain teh water cycle"}}
    assert un.clean_turn(un_, 0, "cna u explain teh water cycle\n\nAnswer in at most 50 words.") == \
        "can you explain the water cycle\n\nAnswer in at most 50 words."
    assert un.clean_turn(un_, 1, "ok") == "ok"


def test_variant_draws_independent_noise():
    cfg = un.UserNoiseConfig(enabled=True, share=1.0)
    variants = [un.noise_user_text(cfg, PROMPT, key="item1", variant=v) for v in range(16)]
    texts = [t for t, _ in variants]
    assert len(set(texts)) > 1                                   # samples of one item get different noise
    assert variants[3] == un.noise_user_text(cfg, PROMPT, key="item1", variant=3)
    assert variants[0] == un.noise_user_text(cfg, PROMPT, key="item1")   # default variant keeps the plain key


def test_noise_verify_step_checks_metadata_and_protection():
    prompt = ('Please quote "quarterly sales" for EUR 42.50 at https://example.com/x and explain why. '
              'I need the figures before the meeting tomorrow morning.')
    cfg = un.UserNoiseConfig(enabled=True, share=1.0, severity={"medium": 1.0})
    noisy, meta = un.noise_user_text(cfg, prompt, key="item7")
    assert meta is not None and noisy != prompt
    um = {**meta, "stage": "generation"}

    def rec(rid, text, un_):
        return {"id": rid, "gen": "x", "keep": True, "drop": [], "usage": {}, "meta": {},
                "rows": [{"id": f"{rid}#r", "source": "x", "messages": [{"role": "user", "content": text},
                                                                         {"role": "assistant", "content": ANSWER}],
                          "meta": {"language": "en", "user_noise": un_}}]}

    from oellm_autoexp.synthgen.record import Record

    st = un.NoiseVerifyStep(un.NoiseVerifyConfig())
    good = st.apply([Record.from_dict(rec("r1", noisy, um))], task=TASK, plan=None)[0]
    assert good.keep and good.meta["noise_verify"]["ok"] is True

    bad_meta = {**um, "sent": {"0": um["sent"]["0"].replace("42.50", "43.50")}}
    bad = st.apply([Record.from_dict(rec("r2", bad_meta["sent"]["0"], bad_meta))], task=TASK, plan=None)[0]
    assert bad.keep and bad.meta["noise_verify"]["ok"] is False
    assert any("protected_changed" in p for p in bad.meta["noise_verify"]["problems"])

    mismatch = dict(um)
    mismatch["sent"] = {"0": "a totally different sentence"}
    mismatch_rec = st.apply([Record.from_dict(rec("r3", noisy, mismatch))], task=TASK, plan=None)[0]
    assert mismatch_rec.meta["noise_verify"]["ok"] is False

    no_meta = {"stage": "export", "severity": "light", "ops": {"letter": 1}}
    missing = st.apply([Record.from_dict(rec("r4", noisy, no_meta))], task=TASK, plan=None)[0]
    assert missing.meta["noise_verify"]["ok"] is False
    dropping = un.NoiseVerifyStep(un.NoiseVerifyConfig(action="drop"))
    dropped = dropping.apply([Record.from_dict(rec("r5", noisy, no_meta))], task=TASK, plan=None)[0]
    assert not dropped.keep


def test_plan_chat_uses_unified_noise_argv():
    from synthgen_helpers import ROOT

    plan = sp.load_plan(ROOT / "config/posttrain/synthgen/cool2t_v1.yaml")
    t = next(x for x in plan.tasks if x.name == "chat")
    argv = sp.task_argv(plan, t, url="http://HEAD:8200", concurrency=4, remaining=10, plan_path="plan.yaml",
                        write_items=False)
    assert "--no-noise" in argv
    kw = json.loads(argv[argv.index("--kwargs") + 1])
    assert kw["user_noise"]["enabled"] is True and kw["user_noise"]["share"] == 0.3
    # a legacy task (no unified noise stage) keeps the pre-unification argv without --no-noise
    old = sp.load_plan(ROOT / "config/posttrain/synthgen/tranche1.yaml")
    got = sp.task_argv(old, next(x for x in old.tasks if x.name == "nothink"), url="u", concurrency=4,
                       remaining=1, write_items=False)
    assert "--no-noise" not in got


def test_chat_generator_unified_user_noise(monkeypatch):
    """chat.run with the unified user_noise block: simulated user turns are noised, metadata is generation-time."""
    import asyncio

    from oellm_autoexp.traces.synth import chat as ch
    from oellm_autoexp.traces.user_sim import UserTurn

    class _Sim:
        def __init__(self, *a, **k):
            self.turn = 0

        def system(self, persona, goal):
            return "sys"

        async def next_message(self, system, msgs):
            self.turn += 1
            if self.turn <= 2:
                return UserTurn(text="could you please explain how the water cycle works for my class",
                                done=False, usage={})
            return UserTurn(text="", done=True, usage={})

    class _Teacher:
        name = "fake"

        async def ask(self, msgs, think=True, key=(), usage=None, **kw):
            return types.SimpleNamespace(content="The water cycle moves water between ocean, air and land.",
                                         reasoning_content="", finish_reason="stop", error="", usage={})

    class _Reply:
        def __init__(self, content):
            self.content, self.reasoning, self.finish_reason, self.usage = content, None, "stop", {}

    class _Client:
        async def chat(self, msgs, n=1, sampling=None, extra_body=None):
            return types.SimpleNamespace(choices=[_Reply("could you please explain how the water cycle works")])

    aux = types.SimpleNamespace(client=_Client(), extra_body={}, think_off={}, name="fake_aux",
                                seed=lambda *k: 1)
    monkeypatch.setattr(ch, "UserSimulator", _Sim)
    monkeypatch.setattr(ch, "user_message_problems", lambda *a, **k: [])
    monkeypatch.setattr(ch, "lang_problems", lambda *a, **k: [])
    monkeypatch.setattr(ch, "check_assistant", lambda rep, *a, **k: ({"role": "assistant", "content": rep.content}, []))

    item = {"id": "c1", "persona": "a teapot", "task": sorted(ch.CHAT_TASKS)[0], "lang": "en", "think": False}
    un_cfg = un.UserNoiseConfig(enabled=True, share=1.0, severity={"medium": 1.0})
    import dataclasses

    recs = asyncio.run(ch.run(_Teacher(), aux, [item], n=1, concurrency=1,
                              user_noise=dataclasses.asdict(un_cfg)))
    assert recs and recs[0]["meta"].get("user_noise")
    um = recs[0]["meta"]["user_noise"]
    assert um["stage"] == "generation" and um["clean"] and um["sent"]
    users = [m["content"] for m in recs[0]["rows"][0]["messages"] if m["role"] == "user"]
    assert any(um["sent"]["0"] in u for u in users) and users[0] != um["clean"]["0"]
    assert "noise" not in recs[0]["meta"]


def test_noise_step_export_rows_pass_noise_verify():
    recs = [_rec(i) for i in range(12)]
    step = un.NoiseStep(un.NoiseStepConfig(noise=un.UserNoiseConfig(enabled=True, share=1.0), keep_clean=True))
    out = step.apply(recs, task=TASK, plan=None)
    ver = un.NoiseVerifyStep(un.NoiseVerifyConfig(action="flag")).apply(out, task=TASK, plan=None)
    noised = [r for r in ver if (r.rows[0].get("meta") or {}).get("user_noise")]
    assert noised and all(r.meta["noise_verify"]["ok"] for r in noised)
    assert all("clean" in r.rows[0]["meta"]["user_noise"] and "sent" in r.rows[0]["meta"]["user_noise"]
               for r in noised)
    assert noised[0].rows[0]["meta"]["user_noise"]["stage"] == "export"


def test_noise_step_multi_row_record_and_verify():
    """A multi-row record (levels: 2 rows per item) noises every row; rec.meta does not make a sibling 'already'."""
    from oellm_autoexp.synthgen.record import Record

    def mkrec(i):
        return Record.from_dict({
            "id": f"l{i}", "gen": "levels", "keep": True, "drop": [], "usage": {}, "meta": {"teacher": "fake"},
            "rows": [{"id": f"l{i}#medium", "source": "synth_levels",
                      "messages": [{"role": "user", "content": PROMPT},
                                   {"role": "assistant", "content": ANSWER}],
                      "meta": {"thinking_level": "medium", "arm": "medium"}},
                     {"id": f"l{i}#high", "source": "synth_levels",
                      "messages": [{"role": "user", "content": PROMPT},
                                   {"role": "assistant", "content": ANSWER}],
                      "meta": {"thinking_level": "high", "arm": "high"}}]})

    recs = [mkrec(i) for i in range(20)]
    out = un.NoiseStep(un.NoiseStepConfig(noise=un.UserNoiseConfig(enabled=True, share=1.0,
                                                                   severity={"heavy": 1.0}), keep_clean=True)) \
        .apply(recs, task=TASK, plan=None)
    rows = [r for rec in out for r in rec.rows]
    assert all((r["meta"].get("user_noise") or {}).get("clean") for r in rows)   # both rows of every record noised
    ver = un.NoiseVerifyStep(un.NoiseVerifyConfig(action="flag")).apply(out, task=TASK, plan=None)
    assert all(rec.meta["noise_verify"]["ok"] for rec in ver)


def test_chat_noise_meta_drops_a_rejected_turn(monkeypatch):
    """A user turn popped when its assistant reply fails must not stay in meta.user_noise (verify would flag it)."""
    import asyncio
    import dataclasses

    from oellm_autoexp.synthgen.record import Record
    from oellm_autoexp.traces.synth import chat as ch
    from oellm_autoexp.traces.user_sim import UserTurn

    class _Sim:
        def __init__(self, *a, **k):
            self.turn = 0

        def system(self, persona, goal):
            return "sys"

        async def next_message(self, system, msgs):
            self.turn += 1
            if self.turn <= 3:
                return UserTurn(text="could you please explain how the water cycle works for my class today",
                                done=False, usage={})
            return UserTurn(text="", done=True, usage={})

    calls = {"n": 0}

    class _Teacher:
        name = "fake"

        async def ask(self, msgs, think=True, key=(), usage=None, **kw):
            return types.SimpleNamespace(content="The water cycle moves water between ocean, air and land.",
                                         reasoning_content="", finish_reason="stop", error="", usage={})

    class _Reply:
        def __init__(self, content):
            self.content, self.reasoning, self.finish_reason, self.usage = content, None, "stop", {}

    class _Client:
        async def chat(self, msgs, n=1, sampling=None, extra_body=None):
            return types.SimpleNamespace(choices=[_Reply("could you please explain how the water cycle works")])

    def check(rep, *a, **k):
        calls["n"] += 1
        if calls["n"] > 2:
            return None, ["bad"]
        return {"role": "assistant", "content": rep.content}, []

    aux = types.SimpleNamespace(client=_Client(), extra_body={}, think_off={}, name="fake_aux",
                                seed=lambda *k: 1)
    monkeypatch.setattr(ch, "UserSimulator", _Sim)
    monkeypatch.setattr(ch, "user_message_problems", lambda *a, **k: [])
    monkeypatch.setattr(ch, "lang_problems", lambda *a, **k: [])
    monkeypatch.setattr(ch, "check_assistant", check)
    item = {"id": "c2", "persona": "p", "task": sorted(ch.CHAT_TASKS)[0], "lang": "en", "think": False}
    un_cfg = un.UserNoiseConfig(enabled=True, share=1.0, severity={"heavy": 1.0})
    recs = asyncio.run(ch.run(_Teacher(), aux, [item], n=1, concurrency=1, user_noise=dataclasses.asdict(un_cfg)))
    assert recs and recs[0]["keep"]
    um = recs[0]["meta"]["user_noise"]
    users = [m for m in recs[0]["rows"][0]["messages"] if m["role"] == "user"]
    assert len(users) == 2 and set(um["clean"]) == {"0", "1"}     # the rejected third turn is not in the meta
    ver = un.NoiseVerifyStep(un.NoiseVerifyConfig(action="flag")).apply([Record.from_dict(recs[0])], task=TASK,
                                                                        plan=None)
    assert ver[0].meta["noise_verify"]["ok"] is True


def test_trim_turns():
    meta = {"severity": "light", "ops": {"letter": 2}, "turns": [0, 1, 2],
            "clean": {"0": "a", "1": "b", "2": "c"}, "sent": {"0": "x", "1": "y", "2": "z"}, "stage": "generation"}
    out = un.trim_turns(meta, 2)
    assert set(out["clean"]) == {"0", "1"} and set(out["sent"]) == {"0", "1"} and out["turns"] == [0, 1]
    assert un.trim_turns(meta, 0) is None and un.trim_turns(None, 2) is None


def test_noise_verify_uses_record_meta_when_row_meta_is_a_summary():
    """Intent rows carry only a partial user_noise on the row; the full clean/sent map lives on record meta."""
    cfg = un.UserNoiseConfig(enabled=True, share=1.0, severity={"medium": 1.0})
    noisy, meta = un.noise_user_text(cfg, PROMPT, key="i1")
    from oellm_autoexp.synthgen.record import Record

    rec = Record.from_dict({
        "id": "i1", "gen": "intent", "keep": True, "drop": [], "usage": {},
        "meta": {"teacher": "fake", "user_noise": meta},
        "rows": [{"id": "i1#intent", "source": "synth_intent",
                  "messages": [{"role": "user", "content": noisy}, {"role": "assistant", "content": ANSWER}],
                  "meta": {"language": "en", "user_noise": {k: v for k, v in meta.items() if k != "clean"}}}]})
    out = un.NoiseVerifyStep(un.NoiseVerifyConfig(action="flag")).apply([rec], task=TASK, plan=None)[0]
    assert out.keep and out.meta["noise_verify"]["ok"] is True
