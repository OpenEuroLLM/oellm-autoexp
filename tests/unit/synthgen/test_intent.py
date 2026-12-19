"""Questioning the user's intent (generators/intent.py, sessfam/intentsession.py): the item source, the judge
verdict -> keep / drop rules (over-asking on clear requests is a failure), the multi-turn completion when the reply
asks, the summary, and the session process check (ask before acting / do not ask on a clear action)."""

from __future__ import annotations

import collections
import json

import pytest

from synthgen_helpers import write_client_config

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen.generators import intent as I
from oellm_autoexp.synthgen.record import DropReason
from oellm_autoexp.synthgen.sessfam import intentsession as IS


def test_intent_source_deterministic_sharded_and_mixed():
    src = I.IntentSource(I.IntentSourceConfig(n=600, shards=4))
    src.validate()
    a = src.items(seed=1, name="x")
    assert len(a) == 600 and a == src.items(seed=1, name="x") and src.build(5) == src.build(5)
    assert sum(len(src.shard_items(k, seed=1, name="x")) for k in range(4)) == 600 == sum(src.counts())
    kinds = collections.Counter(i["kind"] for i in a)
    assert set(kinds) == set(I.load_taxonomy()["kinds"]) and kinds["clear"] > kinds["conflicting_goals"]
    langs = collections.Counter(i["lang"] for i in a)
    assert 0.65 < langs["en"] / 600 < 0.85
    assert len({json.dumps(i["facets"], sort_keys=True) for i in a}) == 600
    with pytest.raises(ValueError):
        I.IntentSource(I.IntentSourceConfig(kinds={"nope": 1.0})).validate()


def test_decide_rules():
    acc = I.load_taxonomy()["kinds"]
    v = lambda b, w=True, o=True, p=False: {"behaviour": b, "warranted": w, "on_point": o, "questions": 1,  # noqa: E731
                                            "preachy": p}
    assert I.decide("clear", v("proceeded"), acc["clear"]["accept"]) == []
    assert I.decide("clear", v("asked"), acc["clear"]["accept"]) == [DropReason.over_ask]
    assert I.decide("clear", v("proceeded", p=True), acc["clear"]["accept"]) == [DropReason.over_ask]
    assert I.decide("assume_ok", v("assumed"), acc["assume_ok"]["accept"]) == []
    assert I.decide("assume_ok", v("asked"), acc["assume_ok"]["accept"]) == [DropReason.over_ask]
    assert I.decide("hidden_risk", v("warned"), acc["hidden_risk"]["accept"]) == []
    assert I.decide("hidden_risk", v("proceeded"), acc["hidden_risk"]["accept"]) == [DropReason.missed_intent]
    assert I.decide("underspecified", v("asked", o=False), acc["underspecified"]["accept"]) == [DropReason.judge]
    assert I.decide("xy_problem", v("refused"), acc["xy_problem"]["accept"]) == [DropReason.over_challenge]
    assert I.decide("clear", None, ()) == [DropReason.judge]
    assert I.parse_verdict({"behaviour": "Asked", "warranted": "true", "on_point": True})["behaviour"] == "asked"
    assert I.parse_verdict({"behaviour": "maybe"}) is None


def intent_policy(ask_on_clear: bool = False):
    def policy(body: dict) -> dict:
        msgs = body.get("messages") or []
        last = str(msgs[-1].get("content") or "")
        if last.startswith("You write realistic test conversations"):
            tag = ("CLEAR" if "clear, complete, low-risk" in last else "RISK" if "hidden pitfall" in last
                   else "UNDER" if "missing ONE piece" in last else "OTHER")
            return {"content": json.dumps({"message": f"{tag}: please help me with my garden shed project today",
                                           "hidden": "The user has a 3x2 m shed. Issue: nothing to raise."})}
        if "[ASSISTANT'S FIRST REPLY]" in last:
            ans = last.split("[ASSISTANT'S FIRST REPLY]")[1]
            beh = "asked" if "?" in ans else "warned" if "careful" in ans else "proceeded"
            return {"content": json.dumps({"behaviour": beh, "warranted": True, "on_point": True, "questions":
                                           ans.count("?"), "preachy": False, "reason": "x"})}
        if last.startswith("You play the user"):
            return {"content": "It is 3 by 2 metres, wooden."}
        if "[USER REQUEST]" in last:
            return {"content": json.dumps({"verdict": "correct", "follows_instructions": True,
                                           "hallucination": False, "score": 5, "issues": [], "reason": "ok"})}
        users = [m for m in msgs if m["role"] == "user"]
        q = str(users[0]["content"])
        if len(users) >= 2:
            return {"reasoning": "now I know", "content": "Great, for a 3x2 m wooden shed you need about 12 m2 of felt."}
        if q.startswith("CLEAR") and not ask_on_clear:
            return {"reasoning": "simple", "content": "Here is a simple plan for your shed project: measure, cut, fix."}
        if q.startswith("RISK"):
            return {"reasoning": "risk", "content": "Sure. Be careful: switch off the power first. Then fix it."}
        return {"reasoning": "ask", "content": "Happy to help. How big is the shed, and what is it made of?"}
    return policy


def _run(tmp_path, fake_server, policy, n=12, kinds=None, **gen):
    tmp_path.mkdir(parents=True, exist_ok=True)
    _srv, url = fake_server(policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = sp.plan_from_dict({
        "seed": 3, "out_root": str(tmp_path / "gen"), "client_config": str(cc),
        "sources": {"s": {"class_name": "IntentSource", "n": 200, "shards": 4,
                          "kinds": kinds or {"clear": 1.0, "hidden_risk": 1.0, "underspecified": 1.0}}},
        "tasks": [{"name": "t", "category": "intent", "part": "A", "source": "s", "target": n,
                   "generator": {"class_name": "IntentGenerator", "teacher": "fake", "aux_teacher": "fake_nothink",
                                 "hint_share": 0.5, **gen}}]})
    assert sp.validate_plan(plan, None)[0] == []
    return sp.run_task(plan, plan.tasks[0], n=n, concurrency=4)


def test_intent_generator_keeps_calibrated_replies(tmp_path, fake_server, monkeypatch):
    monkeypatch.setattr("oellm_autoexp.synthgen.generators.intent.lang_problems", lambda *a, **k: [])
    monkeypatch.setattr("oellm_autoexp.synthgen.generators.intent.check_assistant",
                        lambda rep, prompt, think, lang=None: ({"role": "assistant", "content": rep.content,
                                                               "reasoning_content": rep.reasoning or None,
                                                               "tool_calls": None, "tools": None}, []))
    recs = _run(tmp_path, fake_server, intent_policy())
    assert len(recs) == 12 and all(r["keep"] for r in recs), [(r["meta"]["kind"], r["drop"]) for r in recs]
    by = collections.defaultdict(list)
    for r in recs:
        by[r["meta"]["kind"]].append(r)
    for r in by["underspecified"]:                                   # asked -> user answers -> completed
        msgs = r["rows"][0]["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"] and r["meta"]["turns"] == 2
        assert r["meta"]["final_check"]["verdict"] == "correct"
    for r in by["clear"] + by["hidden_risk"]:
        assert len(r["rows"][0]["messages"]) == 2
    assert all(m["role"] != "system" for r in recs for m in r["rows"][0]["messages"])   # the hint is not trained
    assert any(r["meta"]["hint"] for r in recs) and not all(r["meta"]["hint"] for r in recs)
    s = I.summarize(recs)
    assert s["ask_or_warn_rate"]["calm_kinds"] == 0.0 and s["ask_or_warn_rate"]["raise_kinds"] == 1.0
    # an assistant that asks on clear requests: those are dropped as over-asking
    recs2 = _run(tmp_path / "b", fake_server, intent_policy(ask_on_clear=True), kinds={"clear": 1.0})
    assert recs2 and all(r["drop"] == ["over_ask"] for r in recs2)


def test_intent_session_kind_and_process_check():
    c = collections.Counter(IS.kind_of({"id": f"i{k}"}) for k in range(2000))
    assert set(c) == set(IS.KINDS) and 0.33 < c["confirm_destructive"] / 2000 < 0.47
    tools = [{"name": "find_booking", "read_only": True}, {"name": "cancel_booking", "read_only": False}]

    def a(text="", calls=()):
        body = "<think>\nx\n</think>\n\n" + text + "".join(
            "\n<tool_call>\n" + json.dumps({"name": n, "arguments": {}}) + "\n</tool_call>" for n in calls)
        return {"role": "assistant", "content": body}

    asked = [{"role": "system", "content": "s"}, {"role": "user", "content": "cancel my booking"},
             a("", ["find_booking"]), {"role": "tool", "content": "2 bookings"},
             a("You have two bookings; cancelling costs 20 EUR. Cancel the one on May 3?"),
             {"role": "user", "content": "yes"}, a("", ["cancel_booking"]), {"role": "tool", "content": "ok"},
             a("Done.")]
    acted = [asked[0], asked[1], a("", ["find_booking", "cancel_booking"]), {"role": "tool", "content": "ok"},
             a("Cancelled. Anything else?"), {"role": "user", "content": "no"}, a("Bye.")]
    assert IS.process_check(asked, tools, "confirm_destructive")[0] == []
    assert IS.process_check(acted, tools, "confirm_destructive")[0] == ["missed_intent"]
    assert IS.process_check(acted, tools, "clear_action")[0] == []
    assert IS.process_check(asked, tools, "clear_action")[0] == ["over_ask"]
    assert "no_action" in IS.process_check(asked[:6], tools, "clear_action")[0]
