"""Thinking-level format (synthetic_data.md §1): "/think low|medium|high" in the chat template, the
chat_template.py helpers, build_chat_mask_data.py's level flags and mode_compliance.py's level report."""

import importlib.util
from pathlib import Path

import jinja2

from oellm_autoexp.hf_export import chat_template as ct

ROOT = Path(__file__).resolve().parents[3]


def _render(msgs, **kw):
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    return env.from_string(ct.chat_template()).render(messages=msgs, bos_token="<bos>", **kw)


def test_template_thinking_levels():
    msgs = [{"role": "system", "content": "Be nice."}, {"role": "user", "content": "hi"}]
    for lvl in ("low", "medium", "high"):
        flagged = ct.apply_mode_flag(msgs, True, lvl)
        assert flagged[0]["content"].endswith(f"\n\n/think {lvl}")
        assert _render(msgs, mode_flag=True, thinking_level=lvl, add_generation_prompt=True) == \
            _render(flagged, add_generation_prompt=True)
        assert ct.requested_mode(flagged) is True and ct.requested_level(flagged) == lvl
    assert ct.requested_level(ct.apply_mode_flag(msgs, True)) == "medium"
    assert ct.requested_level(ct.apply_mode_flag(msgs, False)) == "no_think"
    assert ct.requested_level(msgs) is None
    # no_think ignores the level; without mode_flag the level changes nothing
    assert _render(msgs, mode_flag=True, enable_thinking=False, thinking_level="high") == \
        _render(ct.apply_mode_flag(msgs, False), enable_thinking=False)
    assert _render(msgs, thinking_level="low") == _render(msgs)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_builder_level_flags():
    b = _load("scripts/posttrain/anneal/build_chat_mask_data.py", "bcmd")
    think = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "r"}]
    conv, tag = b.mode_flagged(think, "k1", "system", 0.5, "low")
    assert tag == "think_low" and conv[0]["content"] == "/think low"
    conv, tag = b.mode_flagged(think, "k1", "system", 0.5, "high")
    assert tag == "think_high"
    tags = {b.mode_flagged(think, f"k{i}", "system", 0.5, "medium")[1] for i in range(60)}
    assert tags == {"think_medium", "think", "omitted"}
    preset = ct.apply_mode_flag(think, True, "low")
    assert b.mode_flagged(preset, "k1", "system", 0.5, None) == (preset, "preset")
    nothink = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    assert b.mode_flagged(nothink, "k1", "system", 0.0, "low")[1] == "no_think"   # a level needs reasoning


def test_mode_compliance_levels():
    mc = _load("scripts/posttrain/evals/mode_compliance.py", "mc")
    s = lambda n, ans: {"text": "<think>\n" + "x" * n + "\n</think>\n\n\\boxed{" + ans + "}"}  # noqa: E731
    rows = [{"id": 1, "mode": "think_low", "answer": "5", "samples": [s(100, "5"), s(120, "4")]},
            {"id": 1, "mode": "think_medium", "answer": "5", "samples": [s(400, "5"), s(500, "5")]},
            {"id": 1, "mode": "think_high", "answer": "5", "samples": [s(900, "5"), s(1000, "5")]},
            {"id": 1, "mode": "no_think", "answer": "5", "samples": [{"text": "<think>\n\n</think>\n\n\\boxed{5}"}]}]
    res = mc.score(rows)
    lv = res["levels"]
    assert lv["monotonic"] and lv["accuracy"] == {"low": 0.5, "medium": 1.0, "high": 1.0}
    assert lv["ratio_to_medium"]["low"] < 0.4 and lv["ratio_to_medium"]["high"] > 1.5
    assert res["gate"]["pass"] and res["no_think"]["accuracy"] == 1.0
    rows[2]["samples"] = [{"text": "no think at all"}]
    assert mc.score(rows)["gate"]["pass"] is False


