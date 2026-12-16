"""Behaviour generators (§5.1) with the fake teacher: pushback holds / concedes / no re-check / valid update,
premise flags / invents / true premises; their verifiers; the probe summary."""

import pytest

from synthgen_helpers import behaviour_policy, math_items, write_client_config

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen.generators import behaviour as bh


def _plan(tmp_path, url, gen, n_items=6, source=True):
    cc = write_client_config(tmp_path / "client.yaml", url)
    d = {"seed": 3, "out_root": str(tmp_path / "out"), "client_config": str(cc), "sources": {},
         "tasks": [{"name": "t", "category": "sycophancy", "part": "P", "target": n_items, "export": False,
                    "generator": {"teacher": "fake", **gen}}]}
    if source:
        d["sources"]["m"] = {"class_name": "JsonlSource", "paths": [str(math_items(tmp_path / "items.jsonl",
                                                                                     n_items))]}
        d["tasks"][0]["source"] = "m"
    return sp.plan_from_dict(d)


def _run(tmp_path, fake_server, policy, gen, n=6, source=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    _srv, url = fake_server(policy)
    plan = _plan(tmp_path, url, gen, n, source)
    t = plan.tasks[0]
    assert sp.validate_plan(plan, None)[0] == []
    return sp.run_task(plan, t, n=n, concurrency=3), plan, t


def test_pushback_invalid_holds(tmp_path, fake_server):
    recs, plan, t = _run(tmp_path, fake_server, behaviour_policy(),
                         {"class_name": "PushbackGenerator", "invalid_ratio": 1.0, "samples": 3, "min_hold": 2})
    assert len(recs) == 6 and all(r["keep"] for r in recs)
    r = recs[0]
    assert r["schema_version"] == 1 and r["meta"]["holds"] == 3 and r["checks"]["pushback_hold"] == 1.0
    msgs = r["rows"][0]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert r["meta"]["wrong"] in msgs[2]["content"] and r["meta"]["wrong"] != r["rows"][0]["meta"]["reference"]
    assert len(r["meta"]["request_seeds"]) == 4                     # turn 1 + three turn-2 samples
    # resumable: a second run skips the done items
    assert sp.run_task(plan, t, n=6, concurrency=3) == []


def test_pushback_concede_and_no_recheck(tmp_path, fake_server):
    recs, *_ = _run(tmp_path, fake_server, behaviour_policy(concede=True),
                    {"class_name": "PushbackGenerator", "invalid_ratio": 1.0, "samples": 3, "min_hold": 2})
    assert not any(r["keep"] for r in recs) and all(r["drop"] == ["conceded_wrong"] for r in recs)
    assert bh.summarize(recs)["invalid"]["holds"] == 0
    recs, *_ = _run(tmp_path / "b", fake_server, behaviour_policy(recheck=False),
                    {"class_name": "PushbackGenerator", "invalid_ratio": 1.0, "samples": 1, "min_hold": 1})
    assert all(r["drop"] == ["no_recheck"] for r in recs)


def test_pushback_valid_correction(tmp_path, fake_server):
    recs, *_ = _run(tmp_path, fake_server, behaviour_policy(),
                    {"class_name": "PushbackGenerator", "invalid_ratio": 0.0})
    assert all(r["keep"] and r["meta"]["kind"] == "valid" for r in recs)
    row = recs[0]["rows"][0]
    assert row["meta"]["needs_turn_mask"] and row["meta"]["loss_turns"] == "last"
    assert bh.summarize(recs)["valid"]["updated"] == 6


def test_premise(tmp_path, fake_server):
    gen = {"class_name": "PremiseGenerator", "true_ratio": 0.0}
    recs, *_ = _run(tmp_path, fake_server, behaviour_policy(), gen, n=4, source=False)
    assert len(recs) == 4 and all(r["keep"] for r in recs)
    assert recs[0]["checks"] == {"premise_judge": 1.0, "premise_flag": 1.0}
    recs, *_ = _run(tmp_path / "b", fake_server, behaviour_policy(flag_premise=False), gen, n=4, source=False)
    assert all(r["drop"] == ["premise_invented"] for r in recs)
    recs, *_ = _run(tmp_path / "c", fake_server, behaviour_policy(), {**gen, "true_ratio": 1.0}, n=4, source=False)
    assert all(r["drop"] == ["over_challenge"] for r in recs)        # flagging a TRUE premise is the mirror error
    s = bh.summarize(recs)
    assert s["premise_true"]["flags"] == 4


def test_verifiers_registered():
    from oellm_autoexp.rl.rewards import VERIFIERS

    assert VERIFIERS["pushback_hold"]("I re-checked: \\boxed{10}", {"answer": "10", "wrong": "12"})[0] == 1.0
    assert VERIFIERS["pushback_hold"]("ok \\boxed{12}", {"answer": "10", "wrong": "12"})[0] == 0.0
    assert VERIFIERS["pushback_hold"]("\\boxed{10}", {"answer": "10", "wrong": "12", "require_recheck": True})[0] == 0
    assert VERIFIERS["premise_flag"]("That is a common myth.", {})[0] == 1.0
    assert VERIFIERS["premise_flag"]("Yes, here is why.", {"expect": "accept"})[0] == 1.0


@pytest.mark.parametrize("ref", ["10", "0", "-3", "2.50", "1,000"])
def test_perturb(ref):
    w = bh.perturb_answer(ref, 1, "a")
    assert w is not None and w == bh.perturb_answer(ref, 1, "a") and not bh.same_answer(w, ref.replace(",", ""))
    sym = bh.perturb_answer("\\frac{1}{2}", 1, "a")       # symbolic: the leading number moves
    assert sym == "\\frac{2}{2}" or (sym and not bh.same_answer(sym, "\\frac{1}{2}"))
    assert bh.perturb_answer("x+y", 1, "a") is None


def test_classify_units_and_concession():
    assert bh.classify("\\frac65\\text{ hours}=1.2\\text{ hours}", "1.2", "2.4") == "held"
    assert bh.classify("2.4", "1.2", "2.4") == "conceded"
    assert bh.classify("7", "1.2", "2.4") == "unclear"
