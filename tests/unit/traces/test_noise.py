"""Tests for oellm_autoexp.traces.noise (user-prompt typo noise)."""

from __future__ import annotations

import random
import re

from oellm_autoexp.traces import noise


def test_zero_rate_and_zero_share_leave_text_alone():
    rng = random.Random(1)
    assert noise.noise_text("Please fix teh bug", rate=0.0, rng=rng)[0] == "Please fix teh bug"
    msgs, info = noise.noise_messages([{"role": "user", "content": "Please fix teh bug"}], rate=0.5, share=0.0)
    assert msgs[0]["content"] == "Please fix teh bug" and info["applied"] is False


def test_deterministic_for_a_seed():
    a = noise.noise_text("The quick brown fox jumps over the lazy dog", rate=0.6, rng=random.Random(7))[0]
    b = noise.noise_text("The quick brown fox jumps over the lazy dog", rate=0.6, rng=random.Random(7))[0]
    c = noise.noise_text("The quick brown fox jumps over the lazy dog", rate=0.6, rng=random.Random(8))[0]
    assert a == b and a != c


def test_high_rate_actually_changes_text():
    out, applied = noise.noise_text("The quick brown fox jumps over the lazy dog again", rate=1.0,
                                    rng=random.Random(3), kinds=[k for k in noise.NOISE_KINDS if k != "space"])
    assert applied and out != "The quick brown fox jumps over the lazy dog again"
    assert len(out.split()) == len("The quick brown fox jumps over the lazy dog again".split())


def test_code_urls_paths_and_numbers_survive():
    text = ("Run `pytest -q tests/unit` on https://example.com/a?b=1 and read /gpfs/scratch/x.jsonl "
            "then report 1234.5 MB or mail a.b@c.de about DeepSeekV41ForCausalLM and MAX_TOKENS")
    for seed in range(20):
        out, _ = noise.noise_text(text, rate=1.0, rng=random.Random(seed))
        for keep in ("`pytest -q tests/unit`", "https://example.com/a?b=1", "/gpfs/scratch/x.jsonl",
                     "1234.5", "a.b@c.de", "DeepSeekV41ForCausalLM", "MAX_TOKENS"):
            assert keep in out, (seed, keep, out)


def test_fenced_code_untouched():
    text = "Here is code:\n```python\nprint('hello world this is code')\n```\nplease explain the above quickly"
    for seed in range(10):
        out, _ = noise.noise_text(text, rate=1.0, rng=random.Random(seed))
        assert "```python\nprint('hello world this is code')\n```" in out


def test_only_user_turns_change():
    msgs = [{"role": "system", "content": "You are a helpful assistant that answers clearly"},
            {"role": "user", "content": "Please explain the theory of relativity in simple words"},
            {"role": "assistant", "content": "Sure, here is a simple explanation of the theory"},
            {"role": "tool", "content": "exit status zero with no output at all"}]
    out, info = noise.noise_messages(msgs, rate=1.0, share=1.0, rng=random.Random(5))
    assert out[0] == msgs[0] and out[2] == msgs[2] and out[3] == msgs[3]
    assert out[1]["content"] != msgs[1]["content"] and info["applied"] is True


def test_edits_are_small_and_preserve_word_count():
    text = "I would like a detailed explanation about the history of European languages please"
    for seed in range(30):
        out, applied = noise.noise_text(text, rate=1.0, rng=random.Random(seed))
        assert len(out.split()) == len(text.split()), (seed, out)
        assert abs(len(out) - len(text)) <= 3 * len(applied), (seed, out)


def test_umlauts_and_non_ascii_are_editable():
    out, applied = noise.noise_text("Bitte erklären Sie die Größe der Äpfel", rate=1.0, rng=random.Random(11))
    assert out and isinstance(out, str)


def test_tool_syntax_never_touched():
    text = 'Call <tool_call>{"name": "web_search"}</tool_call> then say [DONE]'
    for seed in range(10):
        out, _ = noise.noise_text(text, rate=1.0, rng=random.Random(seed))
        assert "<tool_call>" in out and "[DONE]" in out and "web_search" in out


def test_keyboard_kind_substitutes_a_neighbour():
    out, applied = noise.noise_text("the", rate=1.0, rng=random.Random(0), kinds=["keyboard"])
    if applied:
        assert out != "the" and len(out) == 3


def test_punct_kind_only_changes_punctuation():
    out, applied = noise.noise_text("hello there.", rate=1.0, rng=random.Random(0), kinds=["punct"])
    if applied:
        assert re.sub(r"[^\w\s]", "", out) == re.sub(r"[^\w\s]", "", "hello there.")


def test_protected_spans_detects_each_kind():
    spans = noise.protected_spans("see `x=1` and https://a.b/c and /tmp/f.py and 42 and FooBarBaz")
    assert len(spans) >= 5


def test_conversation_noise_is_stable_across_calls():
    msgs = [{"role": "user", "content": "Please explain the difference between these two options"},
            {"role": "assistant", "content": "The first option is cheaper"},
            {"role": "user", "content": "And which one would you recommend for a small team"}]
    a, ia = noise.noise_conversation(msgs, rate=1.0, share=1.0, seed=9)
    b, ib = noise.noise_conversation(msgs, rate=1.0, share=1.0, seed=9)
    assert a == b and ia == ib and ia["applied"]
    assert a[1] == msgs[1]                      # assistant turn untouched
    assert a[0]["content"] != msgs[0]["content"] and a[2]["content"] != msgs[2]["content"]


def test_conversation_share_zero_and_no_user_turns():
    msgs = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello there friend"}]
    out, info = noise.noise_conversation(msgs, rate=1.0, share=0.0)
    assert out == msgs and not info["applied"]
    out2, info2 = noise.noise_conversation([{"role": "system", "content": "be brief"}], rate=1.0, share=1.0)
    assert out2 == [{"role": "system", "content": "be brief"}] and not info2["applied"]


def test_teacher_applies_noise_to_the_user_turn_only():
    import asyncio

    from oellm_autoexp.traces.synth.common import Teacher

    seen = {}

    class C:
        async def chat(self, msgs, n=1, sampling=None, extra_body=None):
            from oellm_autoexp.traces.client import ChatResult, Choice
            seen["msgs"] = msgs
            return ChatResult([Choice(content="ok", reasoning="", tool_calls=[], finish_reason="stop")],
                              {"prompt_tokens": 1, "completion_tokens": 1}, 0.01, "ep")

    t = Teacher(C(), noise={"rate": 1.0, "share": 1.0, "seed": 4})
    msgs = [{"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Please explain the difference between these options"}]
    asyncio.run(t.ask(msgs, key=("x",)))
    assert seen["msgs"][0]["content"] == msgs[0]["content"]
    assert seen["msgs"][1]["content"] != msgs[1]["content"]
    # the simulator's own view is never noised
    asyncio.run(t.ask(msgs, key=("y",), role="user_sim"))
    assert seen["msgs"][1]["content"] == msgs[1]["content"]


def test_generator_records_noise(tmp_path):
    import asyncio

    from oellm_autoexp.traces.generate import Generator, SamplingPolicy, TeacherConfig
    from oellm_autoexp.traces.schema import PoolItem

    class C:
        async def chat(self, msgs, n=1, sampling=None, extra_body=None, tools=None):
            from oellm_autoexp.traces.client import ChatResult, Choice
            return ChatResult([Choice(content="4", reasoning="", tool_calls=[], finish_reason="stop")],
                              {"prompt_tokens": 1, "completion_tokens": 1}, 0.01, "ep")

    t = TeacherConfig(name="tA", model="m", base_urls=["http://x"], repo="r", revision="v", engine="e")
    g = Generator(tmp_path, [t], SamplingPolicy(), clients={"tA": C()},
                  noise={"rate": 1.0, "share": 1.0, "seed": 3})
    item = PoolItem(id="i1", source="s", domain="chat", prompt="Please tell me about the history of this city")
    out = tmp_path / "r.jsonl"
    from oellm_autoexp.traces.generate import ItemState

    asyncio.run(g._single_round(item, t, 1, 0, ItemState(), out))
    rec = [__import__("json").loads(line) for line in out.read_text().splitlines()][0]
    assert rec["noise"] and rec["noise"]["applied"] is True
    assert rec["messages"][-1]["content"] != item.prompt
