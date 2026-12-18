"""Student takeover (synthgen/takeover.py, generators/takeover.py; student_takeover.md) with a scripted fake student
and a scripted fake teacher: error detection, the takeover state the teacher sees, the per-message masks, the
no-error case, ``never``, resumption and the memoized design (pass 2 rebuilds the same task without new requests)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from synthgen_helpers import write_client_config
from test_sessfam import DATA_ANSWERS, GEN_PY, SB, SOL_PY

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen import takeover as tk

QS = [{"id": "q1", "type": "number", "decimals": 2,
       "message": "I have our shop sales here. What is the total amount over all real regions? Two decimals, "
                  "in <answer></answer> tags."},
      {"id": "q2", "type": "text", "message": "Thanks! Which region sold the most? <answer></answer> please."}]


def _users(msgs):
    return [m for m in msgs if m["role"] == "user"]


def teacher_policy(body: dict) -> dict:
    """The teacher: designs the data task; as the assistant (tools in the request) looks, then answers."""
    msgs = body.get("messages") or []
    last = str(msgs[-1].get("content") or "")
    if "You design a realistic, self-contained data-analysis task" in last:
        return {"reasoning": "design", "content": f'<file name="generate.py">\n{GEN_PY}</file>\n'
                f'<file name="solution.py">\n```python\n{SOL_PY}```\n</file>\n<questions>{json.dumps(QS)}</questions>'}
    if body.get("tools"):
        k = len(_users(msgs)) - 1
        if msgs[-1]["role"] == "user":
            return {"reasoning": "look", "content": "", "tool_calls": [{"name": "bash",
                                                                      "arguments": {"command": "cat README.md"}}]}
        return {"reasoning": "The earlier call failed; the data says otherwise. Recomputed.",
                "content": f"<answer>{DATA_ANSWERS[k]}</answer>"}
    return {"content": "ok"}


def _call(name, **args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


def student_policy(kind: str):
    """The student sees OUR format (tools inline in the system turn, no ``tools`` field). ``bad_args``: a schema
    violation first, then a wrong answer; ``clean``: a correct session; ``wrong``: a valid call, a wrong answer."""

    def policy(body: dict) -> dict:
        assert not body.get("tools"), "the student gets the tools inline"
        msgs = body.get("messages") or []
        assert "<tools>" in msgs[0]["content"]
        k = len(_users(msgs)) - 1
        n_asst = sum(m["role"] == "assistant" for m in msgs[[i for i, m in enumerate(msgs) if m["role"] == "user"][-1]:])
        if kind == "bad_args" and k == 0 and n_asst == 0:
            return {"content": "<think>\nI will read it.\n</think>\n\n" + _call("bash", cmd="cat README.md")}
        if n_asst == 0:
            return {"content": "<think>\nlook\n</think>\n\n" + _call("bash", command="cat README.md")}
        ans = DATA_ANSWERS[k] if kind == "clean" else "12"
        return {"content": f"<think>\nanswer\n</think>\n\n<answer>{ans}</answer>"}

    return policy


def _student_cfg(tmp_path: Path, url: str) -> Path:
    p = tmp_path / "student.yaml"
    p.write_text(yaml.safe_dump({"teachers": [{"name": "fake_student", "model": "student", "base_urls": [url],
                                               "sampling": {"temperature": 0.6, "max_tokens": 64},
                                               "max_concurrency": 4, "timeout_s": 30}],
                                 "generation": {"think_off": {"chat_template_kwargs": {"enable_thinking": False}}}}))
    return p


def _plan(tmp_path, cc, scc, inner, source=None, takeover="first_error", target=2, **kw):
    src = source or {"class_name": "FacetSource", "family": "data_task", "n": 50, "shards": 4}
    return sp.plan_from_dict({
        "seed": 3, "out_root": str(tmp_path / "gen"), "client_config": str(cc),
        "sources": {"s": src},
        "tasks": [{"name": "t", "category": "tool", "part": "A", "source": "s", "target": target,
                   "generator": {"class_name": "TakeoverGenerator", "teacher": "fake", "aux_teacher": "fake_nothink",
                                 "runner": kw.pop("runner", "synth_container"), "student": "fake_student",
                                 "student_config": str(scc), "student_label": "fake_115000",
                                 "takeover": takeover, "wait_student_s": 5, "inner": inner, **kw}}]})


DATA_INNER = {"class_name": "DataTaskGenerator", "sandbox": SB}


def _assistants(row):
    return [m for m in row["messages"] if m["role"] == "assistant"]


# --------------------------------------------------------------------------- sessions


def test_session_takeover_invalid_call(tmp_path, fake_server):
    tsrv, turl = fake_server(teacher_policy)
    ssrv, surl = fake_server(student_policy("bad_args"))
    plan = _plan(tmp_path, write_client_config(tmp_path / "client.yaml", turl), _student_cfg(tmp_path, surl),
                 DATA_INNER)
    recs = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)
    assert len(recs) == 1
    r = recs[0]
    assert r["keep"], (r["drop"], r["meta"])
    m = r["meta"]
    assert m["first_error"]["kind"] == "invalid_call" and "schema" in m["first_error"]["detail"]
    assert m["takeover_mode"] == "keep" and m["n_student_turns"] == 1 and m["takeover_step"] == 0
    assert m["student_label"] == "fake_115000" and m["student_clean"] is False and m["replay_diverged"] is None
    assert r["gen"] == "takeover_sess_data" and r["usage"]["student"]["completion"] > 0
    assert r["usage"]["designer"]["completion"] > 0 and r["usage"]["assistant"]["completion"] > 0
    row = r["rows"][0]
    asst = _assistants(row)
    assert asst[0]["train"] is False and all("train" not in a for a in asst[1:])
    assert "cmd" in json.dumps(asst[0]["tool_calls"])                     # the student's wrong call stays
    tool_msgs = [x for x in row["messages"] if x["role"] == "tool"]
    assert tool_msgs[0]["content"].startswith("Error:")                   # ... with its error output
    assert "<tools>" in row["messages"][0]["content"]
    # the teacher's first assistant request: the student's call + the error, the hidden note, ids matching
    treqs = [b for b in tsrv.requests_log if b.get("tools")]
    first = treqs[0]["messages"]
    assert tk.SESSION_NOTE in first[0]["content"]
    a0 = next(x for x in first if x["role"] == "assistant")
    t0 = next(x for x in first if x["role"] == "tool")
    assert a0["tool_calls"][0]["id"] == t0["tool_call_id"] and "cmd" in a0["tool_calls"][0]["function"]["arguments"]
    # the hidden note is not in the row
    assert all(tk.SESSION_NOTE not in str(x.get("content")) for x in row["messages"])
    # the design was requested once (pass 2 rebuilt the task from the memo)
    designs = [b for b in tsrv.requests_log if "You design a realistic" in str(b["messages"][-1]["content"])]
    assert len(designs) == 1


def test_session_clean_and_never(tmp_path, fake_server):
    tsrv, turl = fake_server(teacher_policy)
    _ssrv, surl = fake_server(student_policy("clean"))
    cc, scc = write_client_config(tmp_path / "client.yaml", turl), _student_cfg(tmp_path, surl)
    plan = _plan(tmp_path, cc, scc, DATA_INNER)
    (r,) = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)
    assert not r["keep"] and r["drop"] == ["student_clean"] and r["meta"]["student_clean"] is True
    assert not any(b.get("tools") for b in tsrv.requests_log)             # no teacher assistant turn
    # keep_clean: the clean rollout becomes a fully trained row
    plan = _plan(tmp_path / "k", cc, scc, DATA_INNER, keep_clean=True)
    (r,) = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)
    assert r["keep"] and all("train" not in a for a in _assistants(r["rows"][0]))
    # never: a failing student, no takeover, the first error recorded
    _s2, surl2 = fake_server(student_policy("wrong"))
    (tmp_path / "n").mkdir()
    plan = _plan(tmp_path / "n", cc, _student_cfg(tmp_path / "n", surl2), DATA_INNER, takeover="never")
    n_before = sum(1 for b in tsrv.requests_log if b.get("tools"))
    (r,) = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)
    assert r["drop"] == ["takeover:never"] and r["meta"]["first_error"]["kind"] == "verify_failed"
    assert sum(1 for b in tsrv.requests_log if b.get("tools")) == n_before


def test_session_verify_failed_replace_and_resume(tmp_path, fake_server):
    _t, turl = fake_server(teacher_policy)
    _s, surl = fake_server(student_policy("wrong"))
    plan = _plan(tmp_path, write_client_config(tmp_path / "client.yaml", turl), _student_cfg(tmp_path, surl),
                 DATA_INNER)
    (r,) = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)
    assert r["keep"], (r["drop"], r["meta"])
    m = r["meta"]
    # the student's wrong answer to q1 (step 1) is replaced; its tool call (step 0) stays, untrained
    assert m["error_kind"] == "verify_failed" and m["takeover_mode"] == "replace" and m["n_student_turns"] == 1
    asst = _assistants(r["rows"][0])
    assert asst[0]["train"] is False and "1029.65" in asst[1]["content"] and "train" not in asst[1]
    # resumable: the next run takes the next item
    (r2,) = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)
    assert r2["item_id"] != r["item_id"]


# --------------------------------------------------------------------------- detectors / helpers


def _rec(conv, tools, segs=None, keep=True, drops=()):
    return {"conversation": conv, "tools": tools, "verify": {"ok": keep, "segments": segs or []}, "keep": keep,
            "drop_reasons": list(drops)}


TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]


def _a(text):
    return {"role": "assistant", "content": f"<think>\nx\n</think>\n\n{text}"}


def _t(text):
    return {"role": "tool", "content": f"<tool_response>\n{text}\n</tool_response>"}


def test_session_errors_kinds():
    u = {"role": "user", "content": "do it"}
    conv = [{"role": "system", "content": "s"}, u,
            _a(_call("bash", command="ls")), _t("a.txt"),
            _a('<tool_call>\n{"name": "bash", "arguments": {"command": "ls"\n</tool_call>'), _t("Error: invalid JSON"),
            _a(_call("nope", x=1)), _t("Error: unknown tool 'nope'"),
            _a(_call("bash", command="cat x")), _t("Error: FileNotFoundError: x"),
            _a("done")]
    errs = tk.session_errors(_rec(conv, TOOLS))
    kinds = [(e.step, e.kind, e.mode) for e in errs]
    assert kinds[:3] == [(1, "invalid_call", "keep"), (2, "invalid_call", "keep"), (3, "tool_error", "keep")]
    assert not [e for e in tk.session_errors(_rec(conv, TOOLS), tool_error=False) if e.kind == "tool_error"]
    # repeated identical calls, the third is the error
    rep = [{"role": "system", "content": "s"}, u] + [x for _ in range(3) for x in (_a(_call("bash", command="ls")),
                                                                                   _t("a"))] + [_a("ok")]
    assert [(e.step, e.kind) for e in tk.session_errors(_rec(rep, TOOLS))] == [(2, "repeated_call")]
    # a failed segment verifier: its last step, replace; a cut reply: length
    seg = [{"role": "system", "content": "s"}, u, _a(_call("bash", command="ls")), _t("a"), _a("<answer>3</answer>"),
           {"role": "user", "content": "next"}, _a("<answer>4</answer>")]
    errs = tk.session_errors(_rec(seg, TOOLS, segs=[{"reward": 0.0, "stop_reason": "answer"}], keep=False),
                             calls=[{"finish": "stop"}, {"finish": "stop"}, {"finish": "length"}])
    assert [(e.step, e.kind, e.mode) for e in errs] == [(1, "verify_failed", "replace"), (2, "length", "replace")]
    assert tk.turn_start(seg, 1) == 0 and tk.turn_start(seg, 2) == 2
    # an unlocalized failure: the last step
    errs = tk.session_errors(_rec(seg, TOOLS, keep=False, drops=["end_max_user_turns"]))
    assert [(e.step, e.kind) for e in errs] == [(2, "verify_failed")]
    # not the student's doing: no error
    assert tk.session_errors(_rec(seg, TOOLS, keep=True, drops=["host_leak"])) == []


def test_pick_takeover_modes():
    e = [tk.StepError(3, "tool_error", "keep")]
    assert tk.pick_takeover(e, 6, "first_error", "i", 0) is e[0] and tk.n_prefix_of(e[0]) == 4
    assert tk.pick_takeover(e, 6, "never", "i", 0) is None and tk.pick_takeover([], 6, "first_error", "i", 0) is None
    picks = {tk.pick_takeover(e, 6, "random_step", f"i{k}", 0).step for k in range(40)}
    assert picks <= {0, 1, 2, 3} and len(picks) > 1                     # never after the first error
    assert tk.pick_takeover(e, 6, "random_step", "i1", 0) == tk.pick_takeover(e, 6, "random_step", "i1", 0)


def test_teacher_messages_rebuild_invalid_calls():
    raw = '<think>\nr\n</think>\n\n<tool_call>\n{"name": "bash", "arguments": {"command": "ls"\n</tool_call>'
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "reasoning_content": "r"},
            {"role": "tool", "tool_call_id": "call_0_x", "content": "Error: invalid JSON"}]
    out = tk.teacher_messages(msgs, [raw], tk.SESSION_NOTE)
    a = out[2]
    assert a["tool_calls"][0]["function"]["name"] == "bash" and out[3]["tool_call_id"] == a["tool_calls"][0]["id"]
    assert a["tool_calls"][0]["function"]["arguments"].startswith('{"name": "bash"')
    assert out[0]["content"].endswith(tk.SESSION_NOTE) and a["reasoning_content"] == "r"
    # the student's request: our format, its own text verbatim, tools inline
    ours = tk.ours_from_openai(msgs, TOOLS, [raw])
    assert ours[2]["content"] == raw and "<tools>" in ours[0]["content"] and ours[3]["content"] == "Error: invalid JSON"
    assert tk.leak_problems("Since the previous assistant failed, I") and not tk.leak_problems("The call failed.")


def test_row_messages_mask_through_sft_normalization():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_sft_jsonl", Path(__file__).resolve().parents[3] / "scripts/posttrain/sft/build_sft_jsonl.py")
    sft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sft)
    conv = [{"role": "system", "content": "s\n\n<tools>\n{}\n</tools>"}, {"role": "user", "content": "q"},
            _a('<tool_call>\n{"name": "bash", "arguments": {"command": "ls"\n</tool_call>'), _t("Error: invalid JSON"),
            _a(_call("bash", command="ls")), _t("a.txt"), _a("It is a.txt.")]
    msgs = tk.row_messages(conv, 1)
    asst = [m for m in msgs if m["role"] == "assistant"]
    assert asst[0]["train"] is False and "<tool_call>" in asst[0]["content"] and "train" not in asst[1]
    norm = sft.to_conversation({"messages": msgs})
    assert [m.get("train") for m in norm if m["role"] == "assistant"] == [False, None, None]


# --------------------------------------------------------------------------- chat: mtif / bridge


@pytest.fixture
def fixed_mtif(monkeypatch):
    from oellm_autoexp.rl.rewards import instruction
    from oellm_autoexp.traces.synth import mtif

    steps = [{"user": f"Request {k}. Say OK.", "constraints": [{"type": "marker"}], "kind": "follow", "name": "m"}
             for k in range(3)]
    monkeypatch.setattr(mtif, "plan", lambda *a, **k: [dict(s) for s in steps])
    monkeypatch.setattr(instruction, "check_constraints", lambda text, specs: [("OK" in text) for _ in specs])


def _chat_student(fail_turn: int):
    def policy(body):
        users = _users(body["messages"])
        k = len(users) - 1
        if k == fail_turn:
            return {"content": "<think>\n\n</think>\n\nSure, here is a long answer about the request without it."}
        return {"content": "<think>\n\n</think>\n\nOK, here is the answer to the request you made."}
    return policy


def _chat_teacher(body):
    msgs = body["messages"]
    return {"reasoning": "Answer and keep every instruction.", "content": "OK, the answer that follows all rules."}


ITEMS = [{"id": f"p{i}", "prompt": f"Explain how tides work on planet number {i} in simple terms."} for i in range(4)]


def _items_plan(tmp_path, cc, scc, inner, **kw):
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in ITEMS))
    return _plan(tmp_path, cc, scc, inner, source={"class_name": "JsonlSource", "paths": [str(p)]},
                 runner="synth", **kw)


@pytest.mark.parametrize("mode,fail,n_student,trained", [("keep", 1, 2, 1), ("replace", 1, 1, 2), ("keep", 2, 2, 1)])
def test_mtif_takeover(tmp_path, fake_server, fixed_mtif, mode, fail, n_student, trained):
    tsrv, turl = fake_server(_chat_teacher)
    _s, surl = fake_server(_chat_student(fail))
    plan = _items_plan(tmp_path, write_client_config(tmp_path / "client.yaml", turl), _student_cfg(tmp_path, surl),
                       {"class_name": "MtifGenerator", "think_frac": 1.0}, chat_mode=mode)
    (r,) = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)
    assert r["keep"], (r["drop"], r["meta"])
    m = r["meta"]
    assert m["first_error"]["turn"] == fail and m["first_error"]["kind"] == "if_failed"
    want_mode = "replace" if fail == 2 else mode          # the last turn has no next turn: always replace
    assert m["takeover_mode"] == want_mode and m["n_student_turns"] == n_student
    asst = _assistants(r["rows"][0])
    assert sum(a.get("train") is False for a in asst) == n_student and len(asst) - n_student == trained
    notes = [b for b in tsrv.requests_log if b["messages"][0]["role"] == "system"]
    assert bool(notes) == (want_mode == "keep")
    assert r["usage"]["student"]["completion"] > 0


def test_mtif_clean(tmp_path, fake_server, fixed_mtif):
    _t, turl = fake_server(_chat_teacher)
    _s, surl = fake_server(_chat_student(99))
    plan = _items_plan(tmp_path, write_client_config(tmp_path / "client.yaml", turl), _student_cfg(tmp_path, surl),
                       {"class_name": "MtifGenerator", "think_frac": 0.0})
    recs = sp.run_task(plan, plan.tasks[0], n=2, concurrency=2)
    assert all(r["drop"] == ["student_clean"] and r["meta"]["student_clean"] for r in recs)


DE_1 = "Die Gezeiten entstehen durch die Anziehungskraft des Mondes und der Sonne auf das Wasser der Ozeane."
DE_2 = "Bei Springflut stehen Sonne und Mond in einer Linie, deshalb ist der Unterschied zwischen Ebbe und Flut groß."
EN = "Spring tides happen when the sun and the moon line up, so the difference between high and low tide is large."


def test_bridge_takeover(tmp_path, fake_server, monkeypatch):
    from oellm_autoexp.traces.synth import bridge

    monkeypatch.setattr(bridge, "plan_condition", lambda *a, **k: {
        "condition": "free", "instructed": None, "placement": None, "template": None, "hidden_note": False})

    def teacher(body):
        last = str(body["messages"][-1]["content"])
        if "Write the user's next message" in last:
            return {"content": "Und was passiert genau bei einer Springflut an der Küste von Deutschland?"}
        return {"reasoning": "Die Frage betrifft Gezeiten, ich antworte auf Deutsch.", "content": DE_2}

    def student(body):
        k = len(_users(body["messages"])) - 1
        return {"content": "<think>\n\n</think>\n\n" + (DE_1 if k == 0 else EN)}

    _t, turl = fake_server(teacher)
    _s, surl = fake_server(student)
    p = tmp_path / "items.jsonl"
    p.write_text(json.dumps({"id": "b0", "lang": "de", "prompt": "Wie entstehen eigentlich die Gezeiten am Meer und "
                             "warum gibt es zweimal am Tag Ebbe und Flut?"}) + "\n")
    plan = _plan(tmp_path, write_client_config(tmp_path / "client.yaml", turl), _student_cfg(tmp_path, surl),
                 {"class_name": "BridgeGenerator", "lang_judge": False}, runner="synth",
                 source={"class_name": "JsonlSource", "paths": [str(p)]}, followups=2, chat_mode="replace")
    (r,) = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)
    assert r["keep"], (r["drop"], r["meta"])
    m = r["meta"]
    assert m["first_error"]["turn"] == 1 and m["first_error"]["kind"] == "lang" and m["n_student_turns"] == 1
    asst = _assistants(r["rows"][0])
    assert asst[0]["train"] is False and asst[0]["content"] == DE_1
    assert [a["content"] for a in asst[1:]] == [DE_2, DE_2] and r["rows"][0]["meta"]["language"] == "de"


# --------------------------------------------------------------------------- config


def test_plan_validation(tmp_path):
    cc = write_client_config(tmp_path / "client.yaml", "http://127.0.0.1:1/v1")
    scc = _student_cfg(tmp_path, "http://127.0.0.1:2/v1")
    plan = _plan(tmp_path, cc, scc, DATA_INNER)
    gen = sp.generator_of(plan.tasks[0])
    gen.validate()
    gen.validate_teachers(str(cc))
    assert gen.stem == "takeover_sess_data" and gen.runner == "synth_container"
    with pytest.raises(ValueError, match="synth_container"):
        sp.generator_of(_plan(tmp_path, cc, scc, DATA_INNER, runner="synth").tasks[0]).validate()
    with pytest.raises(ValueError, match="takeover must be"):
        sp.generator_of(_plan(tmp_path, cc, scc, DATA_INNER, takeover="sometimes").tasks[0]).validate()
    with pytest.raises(Exception):
        _plan(tmp_path, cc, scc, DATA_INNER, no_such_option=1)
    bad = _plan(tmp_path, cc, scc, DATA_INNER)
    bad.tasks[0].generator.student = "nobody"
    with pytest.raises(ValueError, match="student"):
        sp.generator_of(bad.tasks[0]).validate_teachers(str(cc))


@pytest.mark.parametrize("followup_ok", [True, False])
def test_bridge_keep_needs_a_next_turn(tmp_path, fake_server, monkeypatch, followup_ok):
    """keep at turn 0: the failed reply stays only when the next user turn can be written; else replace (and with no
    student turn before it, no row: takeover:at_start). A row always has a trained teacher turn."""
    from oellm_autoexp.traces.synth import bridge

    monkeypatch.setattr(bridge, "plan_condition", lambda *a, **k: {
        "condition": "free", "instructed": None, "placement": None, "template": None, "hidden_note": False})

    def teacher(body):
        last = str(body["messages"][-1]["content"])
        if "Write the user's next message" in last:
            return {"content": "Und was passiert genau bei einer Springflut an der Küste von Deutschland?"
                    if followup_ok else "What happens at spring tide on the German coast exactly?"}
        return {"reasoning": "Die Frage betrifft Gezeiten, ich antworte auf Deutsch.", "content": DE_2}

    _t, turl = fake_server(teacher)
    _s, surl = fake_server(lambda body: {"content": "<think>\n\n</think>\n\n" + EN})
    p = tmp_path / "items.jsonl"
    p.write_text(json.dumps({"id": "b0", "lang": "de", "prompt": "Wie entstehen eigentlich die Gezeiten am Meer und "
                             "warum gibt es zweimal am Tag Ebbe und Flut?"}) + "\n")
    plan = _plan(tmp_path, write_client_config(tmp_path / "client.yaml", turl), _student_cfg(tmp_path, surl),
                 {"class_name": "BridgeGenerator", "lang_judge": False}, runner="synth",
                 source={"class_name": "JsonlSource", "paths": [str(p)]}, followups=1, chat_mode="keep")
    (r,) = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)
    m = r["meta"]
    assert m["first_error"]["turn"] == 0 and m["first_error"]["kind"] == "lang"
    if followup_ok:
        assert r["keep"] and m["takeover_mode"] == "keep" and m["n_student_turns"] == 1
        asst = _assistants(r["rows"][0])
        assert asst[0]["train"] is False and asst[0]["content"] == EN and asst[1]["content"] == DE_2
    else:
        assert not r["keep"] and r["drop"] == ["takeover:at_start"] and m["takeover_mode"] == "replace"
