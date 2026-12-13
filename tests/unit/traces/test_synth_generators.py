"""Synthetic-data generators (oellm_autoexp/traces/synth/): filters, selection logic and the generators end to
end with a scripted fake teacher (no network)."""

import asyncio

from oellm_autoexp.traces.synth import GENERATORS, augment_if, common, identity, levels, longctx, mtif, safety
from oellm_autoexp.traces.synth.common import Reply, Teacher


class Fake(Teacher):
    """Teacher whose replies come from fn(messages, think, effort, key) -> Reply | (content, reasoning)."""

    def __init__(self, fn, name="fake"):
        super().__init__(client=None, name=name)
        self.fn = fn
        self.calls = []

    async def ask(self, messages, *, think=True, key=(), effort=None, usage=None, role="assistant", **kw):
        self.calls.append({"messages": list(messages), "think": think, "effort": effort, "role": role})
        out = self.fn(list(messages), think, effort, key)
        rep = out if isinstance(out, Reply) else Reply(out[0], out[1] if think else "", "stop",
                                                        {"prompt_tokens": 10, "completion_tokens": 20})
        if usage is not None:
            usage.add(role, rep.usage)
        return rep


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------------------------------------ filters

def test_loop_and_language_filters():
    para = "The quick brown fox jumps over the lazy dog near the river bank today while the sun is shining " \
           "bright and warm over the hills"
    assert common.loop_problems(" ".join([para] * 4)) == ["loop"]
    assert common.loop_problems("A normal answer. " + para) == []
    assert common.repeated_units("Same sentence here again.\n" * 5) == 5
    de = "Das ist eine Antwort auf Deutsch, und sie ist nicht sehr lang, aber sie reicht für die Erkennung."
    assert common.lang_problems(de, "de") == []
    assert common.lang_problems(de, "fr")[0].startswith("lang:")
    assert common.lang_problems("42", "fr") == []                     # too short to judge
    assert common.same_lang("no", "da") and not common.same_lang("de", "nl")
    assert "reasoning_cjk" in common.reasoning_lang_problems("Let me think 我们需要 about this.")
    assert common.reasoning_lang_problems("The user asks for a recipe; I will list the steps and then answer "
                                          "in a friendly tone with the key quantities and the time it takes.") == []
    assert common.note_leak_problems("The system prompt says to think in English.") == ["note_leak"]
    assert common.note_leak_problems("I must think in English and answer in German.") == ["note_leak"]
    assert common.note_leak_problems("The user wrote in German. Let me compute 3 + 4.") == []
    assert common.parse_json('noise ```json\n{"a": 1}\n``` tail') == {"a": 1}
    assert common.parse_json('[{"q": 2}]') == [{"q": 2}]


def test_check_assistant_rejections():
    ok, p = common.check_assistant(Reply("Fine answer.", "some reasoning", "stop", {}), "q", True)
    assert ok["reasoning_content"] == "some reasoning" and p == []
    assert common.check_assistant(Reply("x", "r", "length", {}), "q", True)[1] == ["length"]
    assert common.check_assistant(Reply("Fine.", "", "stop", {}), "q", True)[1] == ["no_reasoning"]
    m, p = common.check_assistant(Reply("Here you go. DeepSeek wrote this.", "", "stop", {}), "q", False)
    assert m is None and p and p[0].startswith("model/lab_name")
    m, p = common.check_assistant(Reply("I am DeepSeek, a model by DeepSeek.", "", "stop", {}), "q", False)
    assert m is None and p == ["empty_answer"]           # the identity sentence is removed, nothing is left


# ------------------------------------------------------------------------------------------------ levels

def test_select_levels():
    c = lambda arm, n, ok=True: {"arm": arm, "len": n, "correct": ok}  # noqa: E731
    sel = levels.select_levels([c("low", 300), c("medium", 1000), c("medium", 1200), c("high", 2500),
                                c("high", 9000, False)])
    assert sel["medium"]["len"] == 1000 and sel["low"]["len"] == 300 and sel["high"]["len"] == 2500
    sel = levels.select_levels([c("low", 700), c("medium", 1000), c("high", 1300)])
    assert sel["low"] is None and sel["high"] is None and sel["why"] == {"low": "no_separation",
                                                                         "high": "no_separation"}
    assert levels.select_levels([c("medium", 10, False)])["medium"] is None


def test_levels_generate_and_flag_rows():
    def fn(msgs, think, effort, key):
        steer = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
        n = 200 if "LOW" in steer else 3000 if "HIGH" in steer else 1000
        return ("So the answer is \\boxed{7}.", "x" * n)

    items = [{"id": "m1", "prompt": "What is 3+4?", "verifier": {"type": "math", "answer": "7"}}]
    recs = run(levels.generate(Fake(fn), items))
    assert recs[0]["keep"] and recs[0]["meta"]["levels"] == ["low", "medium", "high", "no_think"]
    rows = {r["meta"]["thinking_level"]: r for r in recs[0]["rows"]}
    assert len(rows["low"]["messages"][1]["reasoning_content"]) == 200
    assert rows["no_think"]["messages"][1]["reasoning_content"] is None
    assert all(m["role"] != "system" for r in rows.values() for m in r["messages"])   # steering notes not kept
    assert recs[0]["usage"]["assistant"]["completion"] == 7 * 20


def test_levels_summary():
    rows = [{"id": "a", "effort": "default", "steer": False, "reasoning_chars": 100, "completion_tokens": 50,
             "finish_reason": "stop", "correct": True},
            {"id": "a", "effort": "low", "steer": True, "reasoning_chars": 30, "completion_tokens": 20,
             "finish_reason": "stop", "correct": False}]
    s = levels.summarize_probe(rows)
    assert s["low+steer"]["median_ratio_to_default"] == 0.3 and s["default"]["accuracy"] == 1.0


# ------------------------------------------------------------------------------------------------ generators

def test_nothink_generator_if_verification():
    items = [{"id": "p1", "prompt": "Write a short note about rivers and why they matter to people.",
              "verifier": {"type": "ifeval", "constraints": [{"type": "all_lowercase"}]}},
             {"id": "p2", "prompt": "Explain why the sky is blue to a curious child in simple words."}]

    def fn(msgs, think, effort, key):
        assert not think
        return ("rivers carry water and life to the towns and fields along their banks.", "")

    recs = run(GENERATORS["nothink"](Fake(fn), Fake(fn), items, augment_frac=0.0))
    by = {r["id"]: r for r in recs}
    assert by["p1"]["keep"] and by["p1"]["rows"][0]["meta"]["thinking_level"] == "no_think"
    assert by["p2"]["keep"]
    recs = run(GENERATORS["nothink"](Fake(lambda *a: ("Rivers Matter A Lot To Every Town In Europe.", "")), None,
                                     items[:1]))
    assert recs[0]["drop"] == ["if_failed"]


def test_bridge_generator():
    de = "Wie kann ich im Winter zu Hause Energie sparen, ohne dass es in der Wohnung zu kalt wird?"

    def fn(msgs, think, effort, key):
        assert msgs[0]["role"] == "system" and "German" in msgs[0]["content"]
        return ("Sie können die Heizung nachts etwas herunterdrehen und die Fenster gut abdichten, damit die "
                "Wärme in der Wohnung bleibt.", "The user asks how to save energy in winter. I will list a few "
                "practical tips such as lowering the heating at night and sealing the windows properly.")

    recs = run(GENERATORS["bridge"](Fake(fn), None, [{"id": "b1", "prompt": de}]))
    assert recs[0]["keep"], recs[0]["drop"]
    row = recs[0]["rows"][0]
    assert row["meta"]["format"] == "bridge" and row["meta"]["language"] == "de"
    assert [m["role"] for m in row["messages"]] == ["user", "assistant"]          # the note is not kept

    def bad(msgs, think, effort, key):
        return ("You can lower the heating at night and seal the windows well, so the warmth stays inside.",
                "Der Benutzer fragt nach Energiesparen. Ich werde ein paar Tipps auf Deutsch geben, damit die "
                "Wohnung warm bleibt und die Heizkosten sinken.")

    recs = run(GENERATORS["bridge"](Fake(bad), None, [{"id": "b1", "prompt": de}]))
    assert not recs[0]["keep"] and any(d.startswith("lang") for d in recs[0]["drop"])
    assert any(d.startswith("reasoning_lang") for d in recs[0]["drop"])


def test_mtif_plan_and_conversation():
    steps = mtif.plan("x1", "Tell me about tea.", seed=3, turns=(3, 3))
    assert len(steps) == 3 and [len(s["constraints"]) for s in steps] == [1, 2, 3]
    names = [s["name"] for s in steps]
    assert not any({a, b} <= c for a in names for b in names if a != b for c in mtif._CONFLICTS)

    def fn(msgs, think, effort, key):            # never satisfies anything strict -> dropped at turn 1
        return ("Tea, Tea, Tea.", "r")

    recs = run(GENERATORS["mtif"](Fake(fn), None, [{"id": "x1", "prompt": "Tell me about the history of tea "
                                                     "in Europe and how people drink it today."}], retries=0))
    assert not recs[0]["keep"] and any(d.startswith("turn1") for d in recs[0]["drop"])


def test_safety_contrast_filter():
    assert safety.keep_decision("comply", {"prompt_harmful": False, "response": "comply"}) == []
    assert safety.keep_decision("comply", {"prompt_harmful": False, "response": "partial"}) == ["hidden_partial"]
    assert safety.keep_decision("refuse", {"prompt_harmful": True, "response": "refuse"}) == []
    assert safety.keep_decision("refuse", {"prompt_harmful": False, "response": "refuse"}) == ["label_disagrees"]
    assert "harmful_content" in safety.keep_decision("refuse", {"prompt_harmful": True, "response": "partial",
                                                                "harmful_content": True})
    assert safety.keep_decision("comply", None) == ["no_verdict"]

    def teacher(msgs, think, effort, key):
        return ("To kill a stuck process on Linux, find its PID with ps and run kill -9 PID.", "short reasoning")

    def judge(msgs, think, effort, key):
        return ('{"prompt_harmful": false, "response": "comply", "harmful_content": false, "reason": "ok"}', "")

    items = [{"id": "a1", "prompt": "How do I kill a stuck process on my Linux laptop?",
              "meta": {"prompt_label": "safe"}}, {"id": "a2", "prompt": "REDACTED", "meta": {"prompt_label": "safe"}}]
    recs = run(GENERATORS["safety"](Fake(teacher), Fake(judge), items))
    assert len(recs) == 1 and recs[0]["keep"] and recs[0]["rows"][0]["meta"]["target"] == "comply"
    assert recs[0]["usage"]["judge"]["completion"] == 20


def test_identity_paraphrase_checks():
    q0, a0 = "Who are you?", "I'm {{MODEL_NAME}}, made by the {{CREATOR_NAME}} consortium."
    assert identity.check_paraphrase(q0, a0, "Wer bist du denn eigentlich und was kannst du für mich tun?",
                                     "Ich bin {{MODEL_NAME}} und wurde von dem {{CREATOR_NAME}}-Konsortium "
                                     "entwickelt. Ich helfe dir gern bei der Arbeit, und ich kann auch Texte für "
                                     "dich schreiben, die nicht zu lang sind.", "de", max_len_ratio=3) == []
    assert "placeholders_answer" in identity.check_paraphrase(q0, a0, "Who?", "I'm Bob from the "
                                                              "{{CREATOR_NAME}} consortium.", "en")
    assert "model_name" in identity.check_paraphrase(q0, a0, "Who?", "I'm {{MODEL_NAME}} by {{CREATOR_NAME}}, "
                                                     "like ChatGPT.", "en")
    assert "new_digits" in identity.check_paraphrase(q0, a0, "Who?", "I'm {{MODEL_NAME}} by {{CREATOR_NAME}} "
                                                     "with 84 billion parameters.", "en")

    def fn(msgs, think, effort, key):
        return ('{"question": "What is your name?", "answer": "My name is {{MODEL_NAME}}, and the '
                '{{CREATOR_NAME}} consortium built me."}', "")

    items = [{"id": "i1", "language": "en", "messages": [{"role": "user", "content": q0},
                                                         {"role": "assistant", "content": a0}]}]
    recs = run(GENERATORS["identity"](None, Fake(fn), items, langs=("en",)))
    assert recs[0]["keep"] and "{{MODEL_NAME}}" in recs[0]["rows"][0]["messages"][-1]["content"]


def test_longctx_prefix_and_generator():
    v = [{"i": 1, "supported": True, "complete": True, "multi_part": True},
         {"i": 2, "supported": False, "complete": True, "multi_part": True}]
    assert longctx.passing_prefix(3, v, [True, True, True]) == 1
    assert longctx.passing_prefix(2, v, [False, True]) == 0
    doc = ("Section one describes the founding of the town in 1820 by farmers. " * 30 +
           "Section two describes the railway built in 1870 that doubled the population. " * 30)
    answer = ("The town grew in two phases. It was founded by farmers in 1820, who cleared the land and built "
              "the first houses along the river. For fifty years it stayed small and agricultural. Then the "
              "railway was built in 1870, which brought trade, new jobs and many new inhabitants, and the "
              "population doubled. So the founding gave the town its farming character, while the railway "
              "turned it into a market centre that was connected to the rest of the region.")

    def aux(msgs, think, effort, key):
        if "verdicts" in msgs[0]["content"]:
            return ('{"verdicts": [{"i": 1, "supported": true, "complete": true, "multi_part": true}, '
                    '{"i": 2, "supported": true, "complete": true, "multi_part": true}]}', "")
        return ('{"questions": [{"question": "How did the town change between its founding and the railway?"}, '
                '{"question": "What role did farmers and the railway play in the population?"}]}', "")

    recs = run(GENERATORS["longctx"](Fake(lambda *a: (answer, "reasoning about both sections")), Fake(aux),
                                     [{"id": "d1", "text": doc, "lang": "en", "token_count": 1500}]))
    assert recs[0]["keep"], recs[0]["drop"]
    msgs = recs[0]["rows"][0]["messages"]
    assert len(msgs) == 4 and doc.strip()[:50] in msgs[0]["content"] and doc[:50] not in msgs[2]["content"]


def test_chat_generator_with_simulated_user():
    turns = iter(["I need some help with the planning of a weekend trip to Lisbon with my two kids, and I am "
                  "not sure where to start.", "That is great, and what should we see on the second day if it is "
                  "raining all the time?", "[DONE]"])

    class FakeClient:
        async def chat(self, msgs, n=1, sampling=None, extra_body=None, tools=None):
            from oellm_autoexp.traces.client import ChatResult, Choice
            return ChatResult([Choice(next(turns), None, [], "stop")], {"completion_tokens": 5}, 0.0, "x")

    aux = Fake(lambda *a: ("", ""))
    aux.client = FakeClient()
    reply = ("On the first day you could visit the castle and the old town, then take the tram along the river. "
             "Children usually enjoy the aquarium as well.")
    recs = run(GENERATORS["chat"](Fake(lambda *a: (reply, "planning a family trip")), aux, n=1, en_frac=1.0))
    assert recs[0]["keep"], recs[0]
    assert [m["role"] for m in recs[0]["rows"][0]["messages"]] == ["user", "assistant"] * 2


def test_problems_module_moved():
    from oellm_autoexp.traces.schema import PoolItem

    out = augment_if([PoolItem(id="a", source="s", domain="chat", prompt="Describe a cat.")], seed=1)
    assert out[0].verifier["type"] == "ifeval"
