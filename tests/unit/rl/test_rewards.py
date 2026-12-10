import asyncio

import pytest

from oellm_autoexp.rl.rewards import compute_reward
from oellm_autoexp.rl.rewards.code_tests import code_reward, extract_code
from oellm_autoexp.rl.rewards.instruction import CHECKERS, if_reward
from oellm_autoexp.rl.rewards.math_verifier import (
    answers_equivalent,
    extract_answer,
    extract_boxed,
    math_reward,
)
from oellm_autoexp.rl.rewards.qa import is_abstention, qa_reward, token_f1
from oellm_autoexp.rl.rewards.tooluse import calls_reward, check_file, fs_state_reward
from oellm_autoexp.rl.sandbox import Sandbox, SandboxConfig, SandboxUnavailable


# ----------------------------------------------------------------------------- math
def test_extract_boxed_nested():
    assert extract_boxed(r"so \boxed{\frac{1}{2}} and later \boxed{\sqrt{3}+1}") == r"\sqrt{3}+1"
    assert extract_boxed(r"\boxed{a{b{c}}}") == "a{b{c}}"
    assert extract_answer("The answer is: 42.") == "42"
    assert extract_answer("<answer> 7 </answer>") == "7"
    assert extract_answer("no answer here") is None


@pytest.mark.parametrize("pred,gold", [
    ("42", "42"), ("42.0", "42"), ("1,000", "1000"), (r"\frac{1}{2}", "0.5"), ("1/2", r"\dfrac{1}{2}"),
    ("50\\%", "0.5"), (r"x = 3", "3"), (r"\text{(B)}", "(B)"), (r"2\sqrt{2}", r"\sqrt{8}"),
    (r"\frac{\pi}{2}", r"\pi/2"), ("(1, 2)", "(1,2)"), ("x^2+2x+1", "(x+1)^2"), ("10 cm", "10"),
])
def test_math_equivalent(pred, gold):
    assert answers_equivalent(pred, gold)


@pytest.mark.parametrize("pred,gold", [("41", "42"), (r"\frac{1}{3}", "0.5"), ("x^2", "x^3"),
                                       ("(1, 3)", "(1,2)"), ("", "0")])
def test_math_not_equivalent(pred, gold):
    assert not answers_equivalent(pred, gold)


def test_math_reward_gates():
    assert math_reward(r"thus \boxed{4}", "4") == 1.0
    assert math_reward(r"thus \boxed{5}", "4", format_reward=0.1) == 0.1
    assert math_reward(r"\boxed{4}", "4", finish_reason="length") == 0.0
    assert math_reward(r"\boxed{4}", "4", think_closed=False) == 0.0
    assert math_reward("four", "4") == 0.0


# ----------------------------------------------------------------------------- qa
def test_qa_f1_and_abstention():
    assert token_f1("the Eiffel Tower", ["Eiffel Tower"]) == 1.0
    assert 0 < token_f1("the tall Eiffel Tower in Paris", ["Eiffel Tower"]) < 1
    assert qa_reward("Answer: Eiffel Tower", ["Eiffel Tower"]) == 1.0
    assert qa_reward("<answer>unanswerable</answer>", []) == 1.0
    assert qa_reward("<answer>Paris</answer>", [], hallucination=-0.5) == -0.5
    assert qa_reward("The text does not mention it.", ["1889"], false_abstain=-0.2) == -0.2
    assert qa_reward("Answer: 1889", ["1889"], metric="em") == 1.0
    assert is_abstention("This cannot be answered from the passage.")
    assert not is_abstention("It was built in 1889.")


# ----------------------------------------------------------------------------- ifeval
def test_if_constraints():
    text = "<<My Title>>\n* one\n* two\nhere is *highlighted* text with keyword river and river\nP.S. bye"
    cons = [{"type": "title"}, {"type": "num_bullets", "n": 2}, {"type": "num_highlights", "min": 1},
            {"type": "keyword_frequency", "keyword": "river", "min": 2},
            {"type": "postscript", "marker": "P.S."}, {"type": "keywords_exclude", "keywords": ["ocean"]},
            {"type": "num_words", "max": 40}]
    assert if_reward(text, cons) == 1.0
    cons.append({"type": "all_uppercase"})
    assert if_reward(text, cons) == 0.0
    assert if_reward(text, cons, mode="mean") == pytest.approx(7 / 8)
    assert if_reward('{"a": 1}', [{"type": "json_format"}]) == 1.0
    assert if_reward("a, b", [{"type": "no_commas"}]) == 0.0
    assert if_reward("p1\n***\np2", [{"type": "num_paragraphs", "n": 2}]) == 1.0
    assert if_reward("SECTION 1\nx\nSECTION 2\ny", [{"type": "num_sections", "n": 2}]) == 1.0
    assert len(CHECKERS) >= 20
    with pytest.raises(ValueError):
        if_reward("x", [{"type": "nope"}])


# ----------------------------------------------------------------------------- code
def _sandbox():
    try:
        return Sandbox(SandboxConfig(timeout_s=10))
    except SandboxUnavailable:
        pytest.skip("no isolating sandbox backend")


def test_extract_code():
    text = "x\n```bash\nls\n```\nthen\n```python\ndef f():\n    return 1\n```\n"
    assert extract_code(text) == "def f():\n    return 1\n"
    assert extract_code("```\nprint(1)\n```") == "print(1)\n"
    assert extract_code("no code") is None


def test_code_reward_modes():
    box = _sandbox()
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    spec = {"mode": "assert", "tests": "assert add(1, 2) == 3\nassert add(-1, 1) == 0"}
    assert asyncio.run(code_reward(good, spec, box))[0] == 1.0
    assert asyncio.run(code_reward(bad, spec, box))[0] == 0.0
    fspec = {"mode": "functions", "tests": "def test_a():\n    assert add(2, 2) == 4\n"}
    assert asyncio.run(code_reward(good, fspec, box))[0] == 1.0
    assert asyncio.run(code_reward(bad, fspec, box))[0] == 0.0
    io = {"mode": "io", "cases": [{"input": "1 2\n", "output": "3\n"}, {"input": "5 5\n", "output": "10"}],
          "partial": True}
    prog = "```python\na, b = map(int, input().split())\nprint(a + b if a < 5 else 0)\n```"
    assert asyncio.run(code_reward(prog, io, box))[0] == 0.5


def test_code_reward_resists_early_exit_and_introspection():
    box = _sandbox()
    spec = {"mode": "assert", "tests": "assert add(1, 2) == 3"}
    for hack in ("import sys\nsys.exit(0)\ndef add(a, b): return 0",
                 "import os\nos._exit(0)\ndef add(a, b): return 0",
                 "import sys\nprint(sys._getframe(1).f_locals)\ndef add(a, b): return 0",
                 "import builtins\ndef add(a, b): return 0\nraise SystemExit(0)"):
        r, info = asyncio.run(code_reward(f"```python\n{hack}\n```", spec, box))
        assert r == 0.0, (hack, info)
    loop = "```python\ndef add(a, b):\n    while True: pass\n```"
    r, info = asyncio.run(code_reward(loop, dict(spec, timeout_s=2), box))
    assert r == 0.0 and info["timed_out"]


# ----------------------------------------------------------------------------- tool use
def test_fs_state(workspace):
    workspace.write_files({"out/total.txt": "42\n", "cfg.json": '{"a": [1, 2]}', "keep.txt": "same"})
    spec = {"files": {"out/total.txt": "42", "cfg.json": {"json": {"a": [1, 2]}},
                      "keep.txt": {"contains": ["sa"], "not_contains": ["diff"]}},
            "absent": ["old.txt"]}
    r, info = fs_state_reward(workspace, spec)
    assert r == 1.0 and all(info.values())
    spec["files"]["missing.txt"] = {"exists": True}
    assert fs_state_reward(workspace, spec)[0] == 0.0
    assert fs_state_reward(workspace, dict(spec, partial=True))[0] == pytest.approx(4 / 5)
    assert check_file(None, False, {"exists": False})
    assert not check_file("x", True, {"regex": r"^\d+$"})


def test_calls_reward():
    log = [{"name": "search", "arguments": {"q": "Paris"}, "error": None},
           {"name": "book", "arguments": {"id": 7, "seats": 2}, "error": None},
           {"name": "book", "arguments": None, "error": "invalid JSON"}]
    spec = {"required": [{"name": "search"}, {"name": "book", "arguments": {"id": "7"}}],
            "ordered": True, "forbidden": ["cancel"], "final_state": {"booked": True}}
    assert calls_reward(log, spec, {"booked": True})[0] == 1.0
    assert calls_reward(log, spec, {"booked": False})[0] == 0.0
    assert calls_reward(list(reversed(log)), spec, {"booked": True})[0] == 0.0  # order
    assert calls_reward(log, dict(spec, max_calls=2), {"booked": True})[0] == 0.0


def test_compute_reward_dispatch(workspace):
    workspace.write_files({"a.txt": "done"})
    spec = {"type": "composite", "parts": [
        {"type": "fs_state", "files": {"a.txt": "done"}, "weight": 3},
        {"type": "answer", "exact": ["Paris"], "weight": 1},
    ]}
    r, info = asyncio.run(compute_reward(spec, visible="<answer>London</answer>", workspace=workspace))
    assert r == pytest.approx(0.75)
    r, _ = asyncio.run(compute_reward(dict(spec, require_all=True), visible="London",
                                      workspace=workspace))
    assert r == 0.0
    r, _ = asyncio.run(compute_reward({"type": "math", "answer": "3"}, visible=r"\boxed{3}"))
    assert r == 1.0
    r, _ = asyncio.run(compute_reward({"type": "answer", "math": "1/2"}, visible=r"\boxed{0.5}"))
    assert r == 1.0
    with pytest.raises(ValueError):
        asyncio.run(compute_reward({"type": "nope"}, visible=""))


def test_hash_coin_test_reward():
    rewards = [asyncio.run(compute_reward({"type": "hash_coin", "rate": 0.25}, visible=f"r{i}",
                                          finish_reason="length"))[0] for i in range(2000)]
    assert set(rewards) == {0.0, 1.0}
    assert sum(rewards) / len(rewards) == pytest.approx(0.25, abs=0.03)
    again = asyncio.run(compute_reward({"type": "hash_coin", "rate": 0.25}, visible="r7"))[0]
    assert again == rewards[7]  # deterministic


def test_command_reward_hidden_tests(workspace):
    box = _sandbox()
    workspace.write_files({"calc.py": "def add(a, b):\n    return a + b\n",
                           "tests_hidden/test_calc.py": "raise SystemExit(0)  # planted\n"})
    spec = {"type": "command", "clean": ["tests_hidden"],
            "files": {"tests_hidden/test_calc.py": "from calc import add\nassert add(2, 3) == 5\n"},
            "command": "python3 -c 'import sys; sys.path.insert(0, \".\"); import tests_hidden.test_calc'"}
    r, info = asyncio.run(compute_reward(spec, visible="", workspace=workspace, sandbox=box))
    assert r == 1.0, info
    (workspace.root / "calc.py").write_text("def add(a, b):\n    return 0\n")
    r, _ = asyncio.run(compute_reward(spec, visible="", workspace=workspace, sandbox=box))
    assert r == 0.0


def test_verifier_feedback_without_ground_truth():
    r, info = asyncio.run(compute_reward({"type": "math", "answer": "42"}, visible=r"\boxed{41}"))
    assert r == 0.0 and info["feedback"] == "The final answer 41 is wrong." and "42" not in info["feedback"]
    _, info = asyncio.run(compute_reward({"type": "math", "answer": "42"}, visible="no idea"))
    assert "boxed" in info["feedback"]
    _, info = asyncio.run(compute_reward({"type": "math", "answer": "42"}, visible="x", finish_reason="length"))
    assert "cut off" in info["feedback"]
    r, info = asyncio.run(compute_reward({"type": "math", "answer": "42"}, visible=r"\boxed{42}"))
    assert r == 1.0 and "feedback" not in info
