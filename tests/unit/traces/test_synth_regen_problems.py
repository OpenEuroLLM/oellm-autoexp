"""Seed-only regeneration (synth/regen.py) and problem synthesis (synth/problemgen.py) with a scripted teacher."""

import asyncio
import json

import pytest

from oellm_autoexp.traces.synth import problemgen as pg
from oellm_autoexp.traces.synth import regen
from oellm_autoexp.traces.synth.common import conv_row

from test_synth_generators import Fake  # noqa: E402  (same directory)


def run(c):
    return asyncio.run(c)


def test_user_turns_drop_responses():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "GPT ANSWER"}, {"role": "user", "content": "Q2"}]
    assert regen._user_turns(msgs) == ["Q1", "Q2"]
    assert regen._user_turns(json.dumps(msgs)) == ["Q1", "Q2"]
    assert regen._user_turns(str(msgs)) == ["Q1", "Q2"]                # Silo's python-repr messages
    assert regen._excluded("Magpie-Align/Magpie-Llama") and not regen._excluded("allenai/WildChat-4.8M")


def _seed(mode, turns, lang="en"):
    return {"id": "s:1", "seed_dataset": "allenai/Dolci-Instruct-SFT", "seed_id": "1", "seed_source": "wildchat",
            "turns": turns, "lang": lang, "mode": mode, "name": "dolci_instruct"}


def test_regen_nothink_provenance_and_no_original_response():
    seen = []

    def aux(msgs, think, effort, key):
        seen.append(msgs[-1]["content"])
        return ("Could you describe how photosynthesis works in plants, step by step, for a school project?", "")

    def teacher(msgs, think, effort, key):
        seen.append(msgs[-1]["content"])
        return ("Plants capture light with chlorophyll and use it to turn water and carbon dioxide into sugar, "
                "releasing oxygen as a by-product of the process.", "")

    rec = run(regen.regen_one(Fake(teacher), Fake(aux),
                              _seed("nothink", ["Explain photosynthesis step by step for my school project."])))
    assert rec["keep"], rec["drop"]
    row = rec["rows"][0]
    assert row["meta"]["provenance"] == {"seed_dataset": "allenai/Dolci-Instruct-SFT", "seed_id": "1",
                                         "seed_source": "wildchat", "regenerated_by": "DeepSeek-V4.1-Flash",
                                         "prompt_rewritten": True}
    assert row["messages"][0]["content"].startswith("Could you describe")      # the rewrite, not the seed
    assert not any("GPT ANSWER" in s for s in seen)


def test_regen_identical_rewrite_dropped():
    same = "Explain photosynthesis step by step for my school project."
    rec = run(regen.regen_one(Fake(lambda *a: ("x", "")), Fake(lambda *a: (same, "")), _seed("nothink", [same])))
    assert not rec["keep"] and "rewrite_identical" in rec["drop"]


def test_regen_mtif_judge():
    def aux(msgs, think, effort, key):
        if "follows" in msgs[0]["content"]:
            return ('{"turns": [{"i": 1, "follows": true}, {"i": 2, "follows": false}]}', "")
        return ("Please write a short story about a lighthouse keeper who finds a message in a bottle.", "")

    rec = run(regen.regen_one(Fake(lambda *a: ("Once upon a time a keeper found a bottle on the rocks and read "
                                                "the old letter inside it with great care.", "r")), Fake(aux),
                              _seed("mtif", ["Write a story about a lighthouse keeper.", "Now make it rhyme."])))
    assert not rec["keep"] and rec["drop"] == ["judge_not_following"]


def test_group_id_top_level():
    row = conv_row("a#low", "s", [], group_id="levels:a", thinking_level="low")
    assert row["group_id"] == "levels:a" and "group_id" not in row["meta"]
    assert "group_id" not in conv_row("b", "s", [])


def test_math_problem_self_consistency():
    def teacher(msgs, think, effort, key):
        if "training set" in msgs[0]["content"]:
            return ('{"problem": "How many positive divisors does 360 have?", "answer": "24"}', "r")
        return ("The answer is \\boxed{24}." if key[-1] != 2 else "\\boxed{20}", "count exponents")

    items = pg.math_items([{"id": "d1", "prompt": "Find the number of divisors of 100."}], 1)
    rec = run(pg.gen_math(Fake(teacher), items[0], pg.Usage(), k=3, min_agree=2))
    assert rec["keep"] and rec["meta"]["pass_rate"] == round(2 / 3, 3)
    assert rec["meta"]["task"]["verifier"] == {"type": "math", "answer": "24"}
    assert rec["rows"][0]["meta"]["task_id"] == rec["meta"]["task"]["id"]
    rec = run(pg.gen_math(Fake(lambda m, t, e, k: ('{"problem": "p", "answer": "1"}', "r") if "training" in
                               m[0]["content"] else ("\\boxed{2}", "r")), items[0], pg.Usage()))
    assert not rec["keep"] and rec["drop"] == ["no_agreement"]


def _sandbox_or_skip():
    try:
        return pg._sandbox()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no sandbox: {e}")


def test_code_problem_executed_outputs():
    sb = _sandbox_or_skip()
    good = {"problem": "Read n numbers and print their sum.", "solution": "import sys\nd=sys.stdin.read().split()\n"
            "print(sum(map(int, d[1:])))", "examples": [{"input": "3\n1 2 3\n", "output": "6"}],
            "inputs": ["1\n5\n", "2\n-1 1\n", "4\n1 1 1 1\n", "3\n10 20 30\n", "5\n0 0 0 0 7\n"]}
    rec = run(pg.gen_code(Fake(lambda *a: (json.dumps(good), "r")), {"id": "c", "topic": "t", "level": "easy"},
                          pg.Usage(), sb))
    assert rec["keep"], rec["drop"]
    cases = rec["meta"]["task"]["verifier"]["cases"]
    assert cases[0]["output"].strip() == "6" and len(cases) == 6
    bad = dict(good, examples=[{"input": "3\n1 2 3\n", "output": "7"}])           # statement != solution
    rec = run(pg.gen_code(Fake(lambda *a: (json.dumps(bad), "r")), {"id": "c", "topic": "t", "level": "easy"},
                          pg.Usage(), sb))
    assert "example_mismatch" in rec["drop"]
    trivial = dict(good, solution="print(0)", examples=[], inputs=["1"] * 6)
    rec = run(pg.gen_code(Fake(lambda *a: (json.dumps(trivial), "r")), {"id": "c", "topic": "t", "level": "easy"},
                          pg.Usage(), sb))
    assert "constant_output" in rec["drop"] and "trivial_zero_passes" in rec["drop"]


def test_tool_task_answer_depends_on_data():
    sb = _sandbox_or_skip()
    csv = "id,amount\n" + "\n".join(f"{i},{i * 10}" for i in range(1, 21)) + "\n"
    p = {"files": {"orders.csv": csv, "README.md": "amount in EUR"}, "question": "What is the total amount?",
         "program": "import csv\nprint(sum(int(r['amount']) for r in csv.DictReader(open('orders.csv'))))"}
    rec = run(pg.gen_tool(Fake(lambda *a: (json.dumps(p), "r")), {"id": "t", "theme": "orders"}, pg.Usage(), sb))
    assert rec["keep"], rec["drop"]
    task = rec["meta"]["task"]
    assert task["verifier"] == {"type": "numeric", "value": 2100.0, "abs_tol": 0} and task["tools"] == ["fs", "exec"]
    const = dict(p, program="print(42)")
    rec = run(pg.gen_tool(Fake(lambda *a: (json.dumps(const), "r")), {"id": "t", "theme": "orders"}, pg.Usage(), sb))
    assert "answer_ignores_data" in rec["drop"]
