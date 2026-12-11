"""short_answer / numeric verifiers (rl/rewards/env_answers.py) and their registry dispatch."""

import asyncio

from oellm_autoexp.rl.rewards import VERIFIERS, compute_reward
from oellm_autoexp.rl.rewards.env_answers import normalize, numeric_reward, parse_numbers, \
    short_answer_reward


def sa(text, **spec):
    return short_answer_reward(text, {"type": "short_answer", **spec})[0]


def test_registered():
    assert {"short_answer", "numeric"} <= set(VERIFIERS)


def test_normalize():
    assert normalize("  The  Zürich, Switzerland! ") == "zurich switzerland"
    assert normalize("1,234 km") == "1234 km"
    assert normalize("Saxony-Anhalt") == "saxony anhalt"


def test_short_answer_exact_and_aliases():
    assert sa("<answer>the United States</answer>", answers=["United States", "USA"]) == 1.0
    assert sa("<answer>U.S.A.</answer>", answers=["United States", "U.S.A."]) == 1.0
    assert sa("<answer>Canada</answer>", answers=["United States"]) == 0.0
    assert sa("Answer: zurich", answers=["Zürich"]) == 1.0


def test_short_answer_contains_bounded():
    spec = dict(answers=["Cincinnati"], match="contains", max_extra_tokens=3)
    assert sa("<answer>Cincinnati, Ohio</answer>", **spec) == 1.0
    assert sa("<answer>Cincinnati, Ohio, United States</answer>", **spec) == 1.0
    # listing candidates does not pay: too many extra tokens
    assert sa("<answer>Dayton or Columbus or Cincinnati or Toledo</answer>", **spec) == 0.0
    assert sa("<answer>Cincinnatix</answer>", **spec) == 0.0
    assert sa("<answer>Cincinnati</answer>", answers=["Cincinnati"], match="exact") == 1.0
    assert sa("<answer>Cincinnati, Ohio</answer>", answers=["Cincinnati"], match="exact") == 0.0


def test_short_answer_set():
    spec = dict(answers=["S03, S11, S17"], kind="set")
    assert sa("<answer>S17, s03,S11</answer>", **spec) == 1.0
    assert sa("<answer>S17, S03</answer>", **spec) == 0.0
    assert sa("<answer>S17, S03, S11, S20</answer>", **spec) == 0.0


def test_numeric():
    spec = {"type": "numeric", "value": 1234.5, "abs_tol": 0.01}
    for text in ("<answer>1234.50</answer>", "<answer>$1,234.50</answer>",
                 "<answer>1234.505 USD</answer>", "Answer: 1 234.5"):
        assert numeric_reward(text, spec)[0] == 1.0, text
    assert numeric_reward("<answer>1234.52</answer>", spec)[0] == 0.0
    r, info = numeric_reward("<answer>1234.5 or 1200</answer>", spec)
    assert r == 0.0 and "single number" in info["feedback"]
    assert numeric_reward("<answer>-3</answer>", {"value": -3, "abs_tol": 0})[0] == 1.0
    assert numeric_reward("<answer>45.67%</answer>", {"value": 45.67, "abs_tol": 0.01})[0] == 1.0
    assert parse_numbers("2025-03") == [2025.0, -3.0]


def test_dispatch_truncation_and_feedback():
    spec = {"type": "numeric", "value": 7}
    run = lambda **kw: asyncio.run(compute_reward(spec, **kw))  # noqa: E731
    assert run(visible="<answer>7</answer>")[0] == 1.0
    assert run(visible="<answer>7</answer>", finish_reason="length")[0] == 0.0
    assert run(visible="<answer>7</answer>", think_closed=False)[0] == 0.0
    r, info = run(visible="<answer>8</answer>")
    assert r == 0.0 and info["feedback"] == "The final answer 8 is wrong."
