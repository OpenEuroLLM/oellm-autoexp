"""Multi-turn instructions inside tool sessions (sessfam/ifturns.py): planning (share, determinism, revoke /
override, protected directory lifted before a turn that must write there, the session-language facet), the reply and
tool-call checks, and a data-task session end to end with the fake teacher (instructions in the prompts, checks,
generation-time typo noise)."""

from __future__ import annotations

import collections
import json
import re

from synthgen_helpers import write_client_config

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen.sessfam import ifturns as it

from test_sessfam import GEN_PY, SB, SOL_PY, _call, _users

CFG = it.IfTurnsConfig(share=1.0)


def test_plan_share_determinism_and_mix():
    assert it.plan_session("s1", "data_task", 3, it.IfTurnsConfig()) is None          # share 0 = off
    assert it.plan_session("s1", "unknown_family", 3, CFG) is None
    a = it.plan_session("s1", "data_task", 3, CFG)
    assert a == it.plan_session("s1", "data_task", 3, CFG) and len(a["turns"]) == 3
    half = it.IfTurnsConfig(share=0.5)
    n = sum(it.plan_session(f"s{i}", "data_task", 3, half) is not None for i in range(400))
    assert 160 < n < 240
    ops, langs = collections.Counter(), collections.Counter()
    for i in range(300):
        p = it.plan_session(f"s{i}", "data_task", 3, CFG)
        langs[p["lang"]] += 1
        for t in p["turns"]:
            ops.update(e["op"] for e in t["events"])
            # active constraints never conflict
            act = set(t["active"])
            assert not any(frozenset(c) <= act for c in it.load_templates()["conflicts"])
    assert ops["add"] > ops["revoke"] > 0 and ops["override"] > 0
    assert langs["en"] > 150 and len(langs) >= 5


def test_override_later_wins_and_revoke():
    seen = set()
    for i in range(400):
        p = it.plan_session(f"o{i}", "data_task", 4, CFG)
        for k, t in enumerate(p["turns"]):
            for e in t["events"]:
                if e["op"] == "override" and e["replaces"] == "max_words":
                    assert "min_words" in t["active"] and "max_words" not in t["active"]
                    seen.add("words")
                if e["op"] == "revoke":
                    assert e["cid"] not in t["active"]
                    seen.add("revoke")
    assert seen == {"words", "revoke"}


def test_protected_dir_lifted_before_regression_turn_and_base_lang():
    segs = [{}, {"must_keep": ["tests/test_regression.py"]}, {}]
    lifted = 0
    for i in range(300):
        p = it.plan_session(f"r{i}", "synth_repo", 3, it.IfTurnsConfig(share=1.0, tool_share=1.0), segs)
        assert "protect_dir" not in p["turns"][1]["active"]
        lifted += any(e["op"] == "revoke" and e.get("auto") for e in p["turns"][1]["events"])
    assert lifted > 0
    for i in range(200):
        p = it.plan_session(f"b{i}", "data_task", 3, CFG, base_lang="de")
        assert p["lang"] == "de" and all("language" not in t["active"] for t in p["turns"])


def test_apply_plan_puts_texts_into_prompts():
    session = {"id": "x", "segments": [{"prompt": "Q1 <answer></answer>"}, {"prompt": "Q2"}, {"prompt": "Q3"}]}
    p = it.plan_session("x", "data_task", 3, CFG)
    out = it.apply_plan(session, p)
    for seg, turn, orig in zip(out["segments"], p["turns"], session["segments"]):
        for e in turn["events"]:
            assert e["text"] in seg["prompt"]
        assert orig["prompt"].strip() in seg["prompt"]
    assert session["segments"][0]["prompt"] == "Q1 <answer></answer>"                 # input untouched


def _asst(text="", calls=()):
    body = "<think>\nx\n</think>\n\n" + text
    for c in calls:
        body += "\n<tool_call>\n" + json.dumps({"name": c[0], "arguments": c[1]}) + "\n</tool_call>"
    return {"role": "assistant", "content": body}


def test_tool_and_answer_checks():
    w = lambda name, **a: {"name": name, "args": a}  # noqa: E731
    assert it.writes(w("write_file", path="out.txt")) and it.writes(w("bash", command="echo x > out.txt"))
    assert not it.writes(w("bash", command="cat a.csv | sort > /tmp/x")) and not it.writes(w("bash", command="ls -la"))
    assert it.writes(w("python", code="df.to_csv('clean.csv')")) and not it.writes(w("python", code="print(1)"))
    assert it.writes(w("edit_file", path="/workspace/tests/test_a.py"), "tests/")
    assert not it.writes(w("edit_file", path="pkg/core.py"), "tests/")
    assert it.deletes(w("bash", command="rm -f tmp.txt")) and it.deletes(w("python", code="os.remove('a')"))
    assert not it.deletes(w("bash", command="grep -rn foo ."))
    msgs = [_asst("Let me look at the readme.", [("bash", {"command": "cat README.md"})]),
            {"role": "tool", "content": "..."}, _asst("", [("python", {"code": "print(2)"})]),
            {"role": "tool", "content": "2"}, _asst("the answer is <answer>2</answer>\nP.S. done")]
    assert it.check_tools("max_calls", {"n": 2}, msgs) and not it.check_tools("max_calls", {"n": 1}, msgs)
    assert not it.check_tools("no_tool", {"tool": "python"}, msgs) and it.check_tools("no_tool", {"tool": "grep"}, msgs)
    assert not it.check_tools("explain_before_call", {}, msgs)                      # the python call is unexplained
    assert not it.check_tools("show_command", {}, msgs)
    shown = [_asst("I will run `cat README.md` now.", [("bash", {"command": "cat README.md"})])]
    assert it.check_tools("show_command", {}, shown) and it.check_tools("read_only", {}, shown)
    final = "the answer is <answer>2</answer>\np.s. done"
    assert it.check_answer("postscript", {}, final) and it.check_answer("lowercase", {}, final)
    assert it.check_answer("max_words", {"n": 10}, final) and not it.check_answer("min_words", {"n": 50}, final)
    assert it.check_answer("json_keys", {"keys": ["answer", "files"]}, '```json\n{"answer": 1, "files": []}\n```')
    assert not it.check_answer("json_keys", {"keys": ["answer"]}, '{"answer": 1, "x": 2}')
    assert it.check_answer("end_phrase", {"phrase": "Hope this helps!"}, "Done.\n\nHope this helps!")


def test_check_conversation_per_turn():
    plan = {"turns": [{"active": {"lowercase": {}}, "events": []},
                      {"active": {"lowercase": {}, "max_calls": {"n": 1}}, "events": []}]}
    conv = [{"role": "system", "content": "s"}, {"role": "user", "content": "q1"},
            _asst("", [("bash", {"command": "ls"})]), {"role": "tool", "content": "a"}, _asst("all lowercase here"),
            {"role": "user", "content": "q2"}, _asst("", [("bash", {"command": "ls"}), ("bash", {"command": "pwd"})]),
            {"role": "tool", "content": "a"}, _asst("Capital Letters")]
    probs, res = it.check_conversation(conv, plan)
    assert probs == ["if_failed:lowercase", "if_failed:max_calls"]
    assert res == [{"lowercase": True}, {"lowercase": False, "max_calls": False}]


# --------------------------------------------------------------------------- end to end (fake teacher, data task)

ANSWERS = ["1029.65", "north"]


def obedient_policy(body: dict) -> dict:
    """The data-task fake teacher that follows the English instructions of the user turns."""
    msgs = body.get("messages") or []
    last = str(msgs[-1].get("content") or "")
    if "You design a realistic, self-contained data-analysis task" in last:
        qs = [{"id": "q1", "type": "number", "decimals": 2,
               "message": "I have our shop sales here. What is the total amount over all real regions? Two decimals, "
                          "in <answer></answer> tags."},
              {"id": "q2", "type": "text", "message": "Thanks! Which region sold the most? <answer></answer> please."}]
        return {"reasoning": "design", "content": f'<file name="generate.py">\n{GEN_PY}</file>\n'
                f'<file name="solution.py">\n```python\n{SOL_PY}```\n</file>\n<questions>{json.dumps(qs)}</questions>'}
    if not body.get("tools"):
        return {"content": "ok"}
    users = _users(msgs)
    said = "\n".join(str(m["content"]) for m in users)
    k = len(users) - 1
    if msgs[-1]["role"] == "user":
        tool = "python" if "`bash`" in said else "bash"
        cmd = {"bash": {"command": "cat README.md"}, "python": {"code": "print(open('README.md').read())"}}[tool]
        first = (cmd.get("command") or cmd["code"])
        return {"reasoning": "look", "content": f"I will read the readme first: {first}",
                "tool_calls": [_call(tool, **cmd)]}
    text = f"<answer>{ANSWERS[k]}</answer>"
    m = re.search(r"exactly (\d+) bullet", said)
    if m:
        text = "\n".join(f"* point {i}" for i in range(int(m.group(1)))) + "\n" + text
    if "P.S." in said or "postscript" in said:
        text += "\nP.S. checked"
    m = re.findall(r"\"([^\"]+)\"", said)
    if m and ("end every reply" in said or "finish each answer" in said):
        text += "\n" + m[-1]
    return {"reasoning": "done", "content": text}


def test_data_session_with_if_turns_and_noise(tmp_path, fake_server):
    _srv, url = fake_server(obedient_policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = sp.plan_from_dict({
        "seed": 3, "out_root": str(tmp_path / "gen"), "client_config": str(cc),
        "sources": {"s": {"class_name": "FacetSource", "family": "data_task", "n": 50, "shards": 4}},
        "tasks": [{"name": "t", "category": "tool", "part": "A", "source": "s", "target": 6,
                   "user_noise": {"enabled": True, "share": 1.0, "severity": {"medium": 1.0}},
                   "generator": {"class_name": "DataTaskGenerator", "teacher": "fake", "aux_teacher": "fake_nothink",
                                 "sandbox": SB, "if_turns": {"share": 1.0, "instr_lang_share": 0.0}}}]})
    assert sp.validate_plan(plan, None)[0] == []
    recs = sp.run_task(plan, plan.tasks[0], n=6, concurrency=3)
    assert len(recs) == 6
    for r in recs:
        assert not r.get("error"), r.get("error")
        meta = r["meta"]
        assert meta["if_turns"]["events"] and len(meta["if_turns"]["results"]) == 2
        users = _users(r["conversation"])
        # the plan's texts went into the prompts (modulo typo noise); the checks agree with a re-check
        probs, _res = it.check_conversation(r["conversation"], _replan(r))
        assert set(probs) == {d for d in r.get("drop_reasons") or [] if d.startswith("if_failed")}
        # the fake follows the tool instructions structurally (one read call, the allowed tool); its text parsing of
        # reply instructions can miss a typo'd one, so only those may fail
        assert set(probs) <= {"if_failed:" + c for c in (*it.ANSWER_KINDS, "explain_before_call", "show_command")}
        assert meta["user_noise"]["stage"] == "generation" and meta["user_noise"]["severity"] == "medium"
        assert all("<answer></answer>" in u["content"] for u in users)
    assert any(r["keep"] for r in recs)


def _replan(rec):
    return it.plan_session(rec["item_id"], "data_task", 2, it.IfTurnsConfig(share=1.0, instr_lang_share=0.0))
