"""Judge harness: parsers, templates, client (cache / retries / reasoning), pairwise both-order logic,
statistics (LC regression, kappa), rubric judging + the rubric_judge RL verifier, meta-eval, all against a
mock OpenAI-compatible judge server."""

from __future__ import annotations

import asyncio
import json
import math
import random
from dataclasses import replace

import pytest

from oellm_autoexp.judges import JudgeClient, load_template, strip_reasoning
from oellm_autoexp.judges import metaeval as ME
from oellm_autoexp.judges import stats as S
from oellm_autoexp.judges.pairwise import battle_label, combine, judge_pairs, judge_pointwise, swap_label
from oellm_autoexp.judges.parse import (parse_json_list, parse_json_list_first, parse_pairwise, parse_rating,
                                        parse_yes_no)
from oellm_autoexp.judges.rubric import generate_rubric, judge_rubric, normalize_rubric, rubric_score
from oellm_autoexp.judges.templates import TEMPLATE_DIR

# --------------------------------------------------------------------------- parsers / templates


def test_parse_pairwise_last_label_wins_and_normalises():
    labels = load_template("pairwise_arenahard_v2").labels
    assert parse_pairwise("format [[A>>B]] ... My final verdict: [[B>A]]", labels) == "B>A"
    assert parse_pairwise("[[ A = B ]]", labels) == "A=B"
    assert parse_pairwise("[[A<B]]", labels) == "B>A" and parse_pairwise("[[B<<A]]", labels) == "A>>B"
    assert parse_pairwise("no verdict", labels) is None
    assert parse_pairwise("[[A]] or [[B]]? I pick [[B]]", {"A": 1, "B": 0, "C": .5}) == "B"


def test_parse_rating_yes_no_json():
    assert parse_rating("Rating: [[8]]") == 8 and parse_rating("rating: 6.5") == 6.5
    assert parse_rating("[[42]]") is None
    assert parse_yes_no("YES") is True and parse_yes_no("**No.**") is False
    assert parse_yes_no("The answer is yes") is True and parse_yes_no("maybe") is None
    assert parse_json_list('["yes", "no"] and later ["no"]') == ["no"]
    assert parse_json_list_first('```json\n[{"item": "x [y]"}]\n```') == [{"item": "x [y]"}]


def test_all_templates_load_and_render():
    # constitution_*.yaml: the principles of ReviseStep (synthgen/revise.py), not a prompt template
    names = [p.stem for p in TEMPLATE_DIR.glob("*.yaml") if p.stem != "judges" and not p.stem.startswith("constitution")]
    assert {"pairwise_arenahard_v2", "pairwise_short", "pointwise_10", "rubric_generate", "rubric_item",
            "rubric_batch", "revise_critique_v1", "revise_answer_v1"} <= set(names)
    fields = {"prompt": "p {x}", "answer_a": "a", "answer_b": "b", "answer": "r", "reference_block": "", "reply_block": "",
              "item": "i", "items": "1. i", "conversation": "p {x}", "failures": "f", "principles": "- x",
              "critique": "p {x}", "language_rule": "",
              # noise_misread_v1 / intent_judge_v1 (mt_noise_intent.md)
              "clean": "p {x}", "noisy": "n", "kind": "k", "hidden": "h", "expected": "e"}
    for n in names:
        t = load_template(n)
        # kind revise: a request to the generating TEACHER (sampled), not a deterministic judge prompt
        assert (t.kind == "revise" or t.sampling.get("temperature") == 0.0) and t.version
        msgs = t.messages(**fields)
        assert msgs[-1]["role"] == "user" and "p {x}" in msgs[-1]["content"]  # braces in values survive
    with pytest.raises(KeyError):
        load_template("pairwise_short").messages(prompt="p")


def test_strip_reasoning():
    assert strip_reasoning("<think>[[A>>B]]</think>\n[[B>A]]") == "[[B>A]]"
    assert strip_reasoning("<think>unfinished") == "" and strip_reasoning(" x ") == "x"


# --------------------------------------------------------------------------- client


def test_client_cache_retry_and_think(mock_judge, tmp_path):
    m = mock_judge(think=True, fail_first=2)
    cache = tmp_path / "cache.jsonl"
    c = JudgeClient(m.url, cache_path=cache, chat_template_kwargs={"enable_thinking": False})
    assert c.model == "mock-judge"
    tpl = load_template("pairwise_short")
    msgs = tpl.messages(prompt="q", answer_a="GOOD", answer_b="meh")
    out = c.judge(msgs, tpl.sampling)
    assert out["text"].endswith("[[A]]") and "<think>" in out["raw"] and not out["cached"]
    assert len(m.requests) == 3  # two 503s retried
    assert m.requests[-1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert m.requests[-1]["temperature"] == 0.0 and m.requests[-1]["seed"] == 0
    assert c.judge(msgs, tpl.sampling)["cached"] and len(m.requests) == 3
    c2 = JudgeClient(m.url, cache_path=cache, chat_template_kwargs={"enable_thinking": False})
    assert c2.judge(msgs, tpl.sampling)["cached"] and len(m.requests) == 3  # reloaded from disk


# --------------------------------------------------------------------------- pairwise


def test_swap_and_battle_labels():
    assert swap_label("A>>B") == "B>>A" and swap_label("B>A") == "A>B" and swap_label("A=B") == "A=B"
    assert swap_label("A") == "B" and swap_label("C") == "C"
    assert [battle_label(x) for x in ("A>>B", "A>B", "A=B", "B>A", "B>>A")] == ["W>>", "W>", "T", "L>", "L>>"]


def test_judge_pairs_both_orders(mock_judge):
    m = mock_judge()
    c = JudgeClient(m.url)
    tpl = load_template("pairwise_arenahard_v2")
    pairs = [{"id": "1", "prompt": "q", "a": "GOOD answer", "b": "BAD answer"},
             {"id": "2", "prompt": "q", "a": "plain", "b": "GOOD"},
             {"id": "3", "prompt": "q", "a": "x", "b": "y"}]
    res = judge_pairs(c, tpl, pairs)
    assert len(m.requests) == 6
    r1, r2, r3 = res
    assert r1.verdict_ab == "A>>B" and r1.verdict_ba == "A>>B" and r1.score_a == 1.0 and r1.final == "a"
    assert r1.consistent and r1.battles == ["W>>", "W>>"]
    assert r2.score_a == 0.25 and r2.final == "b" and r2.consistent
    assert r3.final == "tie" and r3.score_a == 0.5


def test_position_biased_judge_is_inconsistent(mock_judge):
    m = mock_judge(policy=lambda body: "[[A>B]]")  # always prefers the first answer
    c = JudgeClient(m.url)
    tpl = load_template("pairwise_arenahard_v2")
    r = judge_pairs(c, tpl, [{"id": "1", "prompt": "q", "a": "x", "b": "y"}])[0]
    assert r.verdict_ab == "A>B" and r.verdict_ba == "B>A" and r.consistent is False
    assert r.score_a == 0.5 and r.final == "tie"
    r2 = combine("1", tpl, ["[[A>>B]]", "[[A>B]]"], mode="consistent")  # a strongly, then b slightly
    assert r2.consistent is False and r2.final == "tie" and r2.score_a == pytest.approx(0.625)
    assert combine("1", tpl, ["[[A>>B]]", "[[A>B]]"]).final == "a"


def test_pointwise(mock_judge):
    m = mock_judge()
    out = judge_pointwise(JudgeClient(m.url), load_template("pointwise_10"),
                          [{"id": "x", "prompt": "q", "answer": "r", "reference": "ref"}])
    assert out[0]["rating"] == 7 and "[Reference Answer]\nref" in m.requests[0]["messages"][-1]["content"]


# --------------------------------------------------------------------------- statistics


def test_kappa_fleiss_spearman():
    assert S.cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert S.cohen_kappa(list("abab"), list("aabb")) == pytest.approx(0.0)
    # textbook example (Wikipedia): 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> 0.4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert S.cohen_kappa(a, b) == pytest.approx(0.4)
    assert S.fleiss_kappa([["a", "a"], ["b", "b"], ["a", "a"]]) == pytest.approx(1.0)
    assert S.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert S.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_battle_win_rate_and_bootstrap():
    assert S.battle_win_rate(["W>>", "L>"]) == pytest.approx(3 / 4)
    assert S.battle_win_rate(["T", "T"]) == 0.5 and S.battle_win_rate([None]) is None
    lo, hi = S.bootstrap_ci([0, 1] * 50, S.mean, n_boot=300)
    assert lo < 0.5 < hi and hi - lo < 0.3
    lo, hi = S.proportion_ci(50, 100)
    assert lo == pytest.approx(0.404, abs=1e-3) and hi == pytest.approx(0.596, abs=1e-3)


def test_length_controlled_win_rate_removes_length_effect():
    rng = random.Random(0)
    prefs, lm, lb = [], [], []
    for _ in range(3000):
        base = rng.randint(100, 400)
        d = rng.gauss(150, 150)  # the model is longer on average
        p = S._sigmoid(0.0 + 2.0 * math.tanh(d / 200))  # true quality-only win rate = 0.5
        prefs.append(1.0 if rng.random() < p else 0.0)
        lm.append(base + d)
        lb.append(base)
    raw = S.mean(prefs)
    lc, phi = S.lc_win_rate(prefs, lm, lb)
    assert raw > 0.65 and abs(lc - 0.5) < 0.05 and phi > 1.0
    sc, coefs = S.controlled_win_rate(prefs, [[(a - b) / (a + b)] for a, b in zip(lm, lb)])
    assert abs(sc - 0.5) < abs(raw - 0.5) / 1.5 and coefs[0] > 0  # misspecified feature: partial correction


# --------------------------------------------------------------------------- rubric + reward


def test_rubric_generate_and_judge(mock_judge):
    m = mock_judge()
    c = JudgeClient(m.url)
    rub = generate_rubric(c, load_template("rubric_generate"), "Capital of France?", reference="Paris")
    assert [r["item"] for r in rub][:2] == ["The response mentions Paris", "The response mentions France"]
    assert rub[2] == {"item": "The response is polite", "weight": 1.0, "kind": "must"}
    assert len(rub) == 5
    with pytest.raises(ValueError):
        generate_rubric(c, load_template("rubric_generate"), "x", min_items=6)
    ans = "Paris is the capital of France, since 1871 (cites a year? no). Berlin is not."
    per = judge_rubric(c, load_template("rubric_item"), "Capital of France?", ans, rub)
    # items: Paris yes(5), France yes(3), polite (last word "polite") no(1), Berlin: last word "Berlin" -> yes(2),
    # year (last word "year") yes(1) -> (5+3+2+1)/12
    assert per["verdicts"] == [True, True, False, True, True]
    assert per["score"] == pytest.approx(11 / 12)
    bat = judge_rubric(c, load_template("rubric_batch"), "Capital of France?", ans, rub)
    assert bat["verdicts"] == per["verdicts"] and bat["score"] == per["score"]


def test_normalize_rubric_and_score():
    rub = normalize_rubric(["a", {"item": "b", "weight": 99, "kind": "weird"}, {"item": " "}, 3])
    assert rub == [{"item": "a", "weight": 1.0, "kind": "must"}, {"item": "b", "weight": 10.0, "kind": "must"}]
    assert rubric_score(rub, [True, None]) == pytest.approx(1 / 11)
    with pytest.raises(ValueError):
        normalize_rubric([], min_items=1)


def test_rubric_judge_verifier(mock_judge, tmp_path, monkeypatch):
    from oellm_autoexp.rl.rewards import VERIFIERS, compute_reward

    assert "rubric_judge" in VERIFIERS
    m = mock_judge()
    spec = {"type": "rubric_judge", "prompt": "Capital of France?",
            "rubric": [{"item": "The response mentions Paris", "weight": 3},
                       {"item": "The response mentions France", "weight": 1}],
            "judge": {"url": m.url, "template": "rubric_item", "cache": str(tmp_path / "c.jsonl")}}
    r, info = asyncio.run(compute_reward(spec, visible="It is Paris."))
    assert r == pytest.approx(0.75) and info["verdicts"] == [True, False]
    assert "Missed rubric points: The response mentions France" in info["feedback"]
    n = len(m.requests)
    r2, _ = asyncio.run(compute_reward(spec, visible="It is Paris."))
    assert r2 == r and len(m.requests) == n  # deterministic + cached
    r3, info3 = asyncio.run(compute_reward(spec, visible="Paris", finish_reason="length"))
    assert r3 == 0.0 and info3.get("truncated") and len(m.requests) == n
    monkeypatch.setenv("OELLM_JUDGE_URL", m.url)
    spec_env = {**spec, "judge": {"template": "rubric_batch"}}
    r4, _ = asyncio.run(compute_reward(spec_env, visible="Paris, France"))
    assert r4 == 1.0


def test_rubric_judge_infra_error():
    from oellm_autoexp.rl.rewards import compute_reward

    spec = {"type": "rubric_judge", "prompt": "q", "rubric": ["x"],
            "judge": {"url": "http://127.0.0.1:9/v1", "model": "m", "timeout_s": 1, "retries": 1}}
    r, info = asyncio.run(compute_reward(spec, visible="answer"))
    assert r == 0.0 and info.get("infra_error") and not info.get("feedback")


# --------------------------------------------------------------------------- meta-eval


def _export(tmp_path, shape="list"):
    items = [{"id": f"p{i}", "prompt": f"q{i}", "a": "word " * (10 + i), "b": "word " * 5, "lang": "en" if i % 2
              else "de", "category": "chat"} for i in range(6)]
    items.append({"id": "example-1", "prompt": "x", "a": "a", "b": "b"})
    votes = {"p0": ["a", "a", "b"], "p1": ["b", "b"], "p2": ["tie", "bad"], "p3": ["a"], "p4": ["a", "b"],
             "p5": ["b", "b", "b"]}
    labels = [{"labeller": f"u{j}", "id": pid, "v": v, "conf": 2 + (j == 0), "swapped": bool(j % 2)}
              for pid, vs in votes.items() for j, v in enumerate(vs)]
    if shape == "raw":
        d = {"items": {it["id"]: {k: v for k, v in it.items() if k != "id"} for it in items},
             "labels": {}}
        for lab in labels:
            d["labels"].setdefault(lab["labeller"], {"items": {}})["items"][lab["id"]] = {
                k: v for k, v in lab.items() if k not in ("labeller", "id")}
    else:
        d = {"format": "judge-calibration-export/v1", "items": items, "labels": labels}
    p = tmp_path / f"export_{shape}.json"
    p.write_text(json.dumps(d))
    return p


@pytest.mark.parametrize("shape", ["list", "raw"])
def test_metaeval_export_and_agreement(tmp_path, shape):
    items, labels = ME.load_export(_export(tmp_path, shape))
    assert "example-1" not in items and len(labels) == 6
    gold = ME.human_gold(labels)
    assert gold == {"p0": "a", "p1": "b", "p2": None, "p3": "a", "p4": None, "p5": "b"}
    hs = ME.human_summary(items, labels)
    assert hs["labels"] == 13 and hs["labellers"] == 3 and hs["items_multi"] == 5
    judge_rows = [  # p0 right (strong), p1 wrong, p3 tie, p5 right; swap-inconsistent on p1
        {"id": "p0", "verdict_ab": "A>>B", "verdict_ba": "A>B", "score_a": 0.875, "consistent": True, "final": "a"},
        {"id": "p1", "verdict_ab": "A>B", "verdict_ba": "B>A", "score_a": 0.5, "consistent": False, "final": "tie"},
        {"id": "p3", "verdict_ab": "A=B", "verdict_ba": "A=B", "score_a": 0.5, "consistent": True, "final": "tie"},
        {"id": "p5", "verdict_ab": "B>A", "verdict_ba": "B>A", "score_a": 0.25, "consistent": True, "final": "b"},
    ]
    res = ME.agreement(judge_rows, gold, items, n_boot=200)
    assert res["n"] == 4 and res["n_decisive"] == 4
    assert res["accuracy_decisive"] == pytest.approx((1 + 0.5 + 0.5 + 1) / 4)
    assert res["accuracy3"] == pytest.approx(0.5) and res["swap_consistency"] == pytest.approx(3 / 4)
    # decisive single-order verdicts: p0 a (shown 1st), a (shown 2nd); p1 a (1st), b (shown 1st); p5 b (2nd),
    # b (1st) -> first-shown wins in 4 of 6
    assert res["position_a_share"] == pytest.approx(4 / 6)
    assert res["by_lang"]["en"]["n"] == 3
    md = ME.report_markdown("j", res, hs)
    assert "decisive acc" in md and "Fleiss" in md
    gold_c = ME.human_gold(labels, min_conf=3)  # only u0's labels have conf 3
    assert gold_c["p0"] == "a" and gold_c["p1"] == "b"


def test_position_share_counts_shown_order():
    # judge always prefers whatever is shown first: verdict_ab "A>B" (a first), verdict_ba canonical "B>A"
    rows = [{"id": "x", "verdict_ab": "A>B", "verdict_ba": "B>A", "score_a": 0.5, "consistent": False,
             "final": "tie"}]
    res = ME.agreement(rows, {"x": "a"}, {"x": {"a": "1", "b": "2"}})
    assert res["position_a_share"] == 1.0
