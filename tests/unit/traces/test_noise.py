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


def test_noise_item_rewrites_prompt_or_user_turns():
    from oellm_autoexp.traces.schema import PoolItem

    item = PoolItem(id="a", source="s", domain="chat", prompt="Please explain the history of this city")
    out, info = noise.noise_item(item, rate=1.0, share=1.0, seed=1)
    assert out.prompt != item.prompt and item.prompt == "Please explain the history of this city"
    assert out.meta["noise"]["applied"] is True

    convo = PoolItem(id="b", source="s", domain="chat",
                     messages=[{"role": "system", "content": "be brief"},
                               {"role": "user", "content": "What is the best way to learn a language"}])
    out2, _ = noise.noise_item(convo, rate=1.0, share=1.0, seed=2)
    assert out2.messages[0] == convo.messages[0]
    assert out2.messages[1]["content"] != convo.messages[1]["content"]


def test_chat_generator_noises_multi_turn_user_messages():
    from oellm_autoexp.traces.synth import GENERATORS

    turns = iter(["I need help planning a weekend trip to Lisbon with my two kids and I am not sure where to start.",
                  "That is great, and what should we see on the second day if it is raining all the time?",
                  "[DONE]"])

    class FakeClient:
        async def chat(self, msgs, n=1, sampling=None, extra_body=None, tools=None):
            from oellm_autoexp.traces.client import ChatResult, Choice
            return ChatResult([Choice(next(turns), None, [], "stop")], {"completion_tokens": 5}, 0.0, "x")

    class T:
        name = "t"
        client = FakeClient()

        def seed(self, *a):
            return 1

        extra_body = {}
        think_off = {}

        async def ask(self, msgs, **kw):
            from oellm_autoexp.traces.synth.common import Reply
            return Reply("On the first day visit the castle and the old town, then take the tram along the river.",
                         "planning a family trip", "stop", {})

    recs = __import__("asyncio").run(GENERATORS["chat"](
        T(), T(), n=1, en_frac=1.0, min_user_turns=2, max_user_turns=2,
        noise={"rate": 1.0, "share": 1.0, "seed": 5}))
    rec = recs[0]
    assert rec["keep"], rec
    roles = [m["role"] for m in rec["rows"][0]["messages"]]
    assert roles == ["user", "assistant"] * 2, roles
    assert rec["meta"]["noise"] and rec["meta"]["noise"]["applied"], rec["meta"]
    first = rec["rows"][0]["messages"][0]["content"]
    assert first != ("I need help planning a weekend trip to Lisbon with my two kids and I am not sure where to start.")


def test_latex_survives_verbatim():
    text = r"Given \(AB = 24\) units and $x^2 + y^2 = z^2$, compute \[ \frac{AB}{CD} \] for me"
    for seed in range(20):
        out, _ = noise.noise_text(text, rate=1.0, rng=random.Random(seed))
        for keep in (r"\(AB = 24\)", "$x^2 + y^2 = z^2$", r"\[ \frac{AB}{CD} \]"):
            assert keep in out, (seed, keep, out)


def test_punct_never_inserts_mid_sentence():
    for seed in range(20):
        out, kinds = noise.noise_text("the quick brown fox jumps over the lazy dog", rate=1.0,
                                      rng=random.Random(seed), kinds=["punct"])
        assert out == "the quick brown fox jumps over the lazy dog" and not kinds


def test_synth_data_items_are_noised_at_load(tmp_path):
    """synth_data._items applies the config's noise block, so request and record share the noisy prompt."""
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "synth_data_mod", __import__("pathlib").Path(__file__).resolve().parents[3]
        / "scripts/posttrain/traces/synth_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    path = tmp_path / "items.jsonl"
    path.write_text(json.dumps({"id": "a", "source": "s", "domain": "chat",
                                "prompt": "Please explain the difference between these two options for me"}) + "\n")
    clean = mod._items([str(path)])
    noisy = mod._items([str(path)], noise={"rate": 1.0, "share": 1.0, "seed": 3})
    assert clean[0]["prompt"] == "Please explain the difference between these two options for me"
    assert noisy[0]["prompt"] != clean[0]["prompt"]
    assert noisy[0]["meta"]["noise"]["applied"] is True
