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
    # a dropped record keeps its rejected row (keep false): the input of ReviseStep / the preference pairs
    rej = recs[0]["rows"][0]
    assert not recs[0]["keep"] and rej["meta"]["constraints"] == [{"type": "all_lowercase"}]
    assert rej["messages"][-1]["content"].startswith("Rivers Matter")


def test_bridge_generator():
    de = "Wie kann ich im Winter zu Hause Energie sparen, ohne dass es in der Wohnung zu kalt wird?"
    en_reason = ("The user asks how to save energy in winter. I will list a few practical tips such as lowering the "
                 "heating at night and sealing the windows properly.")
    de_reason = ("Der Benutzer fragt nach Energiesparen. Ich werde ein paar Tipps auf Deutsch geben, damit die "
                 "Wohnung warm bleibt und die Heizkosten sinken, und das ist nicht schwer.")
    de_answer = ("Sie können die Heizung nachts etwas herunterdrehen und die Fenster gut abdichten, damit die Wärme "
                 "in der Wohnung bleibt.")
    legacy = {"conditions": {"free": 1.0}, "free_hidden_note": 1.0}

    def fn(msgs, think, effort, key):
        assert msgs[0]["role"] == "system" and "German" in msgs[0]["content"]      # the hidden note
        return de_answer, en_reason

    recs = run(GENERATORS["bridge"](Fake(fn), None, [{"id": "b1", "prompt": de}], **legacy))
    assert recs[0]["keep"], recs[0]["drop"]
    row = recs[0]["rows"][0]
    assert row["meta"]["format"] == "bridge" and row["meta"]["language"] == "de"
    assert [m["role"] for m in row["messages"]] == ["user", "assistant"]          # the note is not kept
    assert row["meta"]["reasoning_lang"] == "en" and row["meta"]["instructed_reasoning_lang"] is None
    assert row["meta"]["reasoning_condition"] == "free" and row["meta"]["hidden_note"] is True

    def bad(msgs, think, effort, key):
        return ("You can lower the heating at night and seal the windows well, so the warmth stays inside.", de_reason)

    recs = run(GENERATORS["bridge"](Fake(bad), None, [{"id": "b1", "prompt": de}], **legacy))
    assert not recs[0]["keep"] and any(d.startswith("lang") for d in recs[0]["drop"])
    # free: reasoning in the input language is allowed (and recorded)
    recs = run(GENERATORS["bridge"](Fake(lambda *a: (de_answer, de_reason)), None, [{"id": "b1", "prompt": de}],
                                    **legacy))
    assert recs[0]["keep"], recs[0]["drop"]
    assert recs[0]["rows"][0]["meta"]["reasoning_lang"] == "de"
    # free: a third language is not
    fr_reason = ("L'utilisateur demande comment économiser de l'énergie en hiver. Je vais donner quelques conseils "
                 "pratiques pour que le logement reste chaud et que les coûts de chauffage baissent.")
    recs = run(GENERATORS["bridge"](Fake(lambda *a: (de_answer, fr_reason)), None, [{"id": "b1", "prompt": de}],
                                    **legacy))
    assert not recs[0]["keep"] and "reasoning_lang:fr" in recs[0]["drop"]


def test_bridge_instructed_conditions_and_retry():
    from oellm_autoexp.hf_export.chat_template import apply_mode_flag, requested_mode
    from oellm_autoexp.traces.synth import bridge

    de = "Wie kann ich im Winter zu Hause Energie sparen, ohne dass es in der Wohnung zu kalt wird?"
    de_answer = ("Sie können die Heizung nachts etwas herunterdrehen und die Fenster gut abdichten, damit die Wärme "
                 "in der Wohnung bleibt.")
    en_reason = ("The user asks how to save energy in winter. I will list a few practical tips such as lowering the "
                 "heating at night and sealing the windows properly.")
    de_reason = ("Der Benutzer fragt nach Energiesparen. Ich werde ein paar Tipps auf Deutsch geben, damit die "
                 "Wohnung warm bleibt und die Heizkosten sinken, und das ist nicht schwer.")
    seen = []

    def stubborn_then_ok(msgs, think, effort, key):          # German reasoning first, English after the reminder
        seen.append(msgs)
        return (de_answer, en_reason if "Important:" in msgs[0]["content"] else de_reason)

    pol = {"conditions": {"instr_en": 1.0}, "instr_system": 1.0, "retries": 1}
    recs = run(GENERATORS["bridge"](Fake(stubborn_then_ok), None, [{"id": "b2", "prompt": de}], **pol))
    r = recs[0]
    assert r["keep"], r["drop"]
    row = r["rows"][0]
    assert row["messages"][0]["role"] == "system" and "English" in row["messages"][0]["content"]
    assert "Important:" not in row["messages"][0]["content"]                     # the reminder is teacher-only
    assert row["meta"]["instructed_reasoning_lang"] == "en" and row["meta"]["reasoning_lang"] == "en"
    assert r["meta"]["tries"] == 2 and len(seen) == 2
    # the /think flag composes with the instruction (last line of the system turn)
    flagged = apply_mode_flag(row["messages"], True)
    assert requested_mode(flagged) is True and flagged[0]["content"].startswith(row["messages"][0]["content"])
    # retries exhausted -> drop
    recs = run(GENERATORS["bridge"](Fake(lambda *a: (de_answer, de_reason)), None, [{"id": "b2", "prompt": de}],
                                    **{**pol, "retries": 0}))
    assert not recs[0]["keep"] and "reasoning_lang:de" in recs[0]["drop"]
    # instructed other language = the input language, in the user message
    pol2 = {"conditions": {"instr_other": 1.0}, "other_input": 1.0, "instr_system": 0.0}
    recs = run(GENERATORS["bridge"](Fake(lambda *a: (de_answer, de_reason)), None, [{"id": "b3", "prompt": de}],
                                    **pol2))
    assert recs[0]["keep"], recs[0]["drop"]
    row = recs[0]["rows"][0]
    assert [m["role"] for m in row["messages"]] == ["user", "assistant"] and "German" in row["messages"][0]["content"]
    assert row["meta"]["instructed_reasoning_lang"] == "de" and row["meta"]["instruction_placement"] == "user"
    recs = run(GENERATORS["bridge"](Fake(lambda *a: (de_answer, en_reason)), None, [{"id": "b3", "prompt": de}],
                                    **pol2, retries=0))
    assert not recs[0]["keep"] and "reasoning_lang:en" in recs[0]["drop"]
    # no_think flag: preset "/no_think" after the instruction, no reasoning, answer language checked
    calls = []

    def nothink(msgs, think, effort, key):
        calls.append(think)
        return de_answer, ""

    recs = run(GENERATORS["bridge"](Fake(nothink), None, [{"id": "b4", "prompt": de}],
                                    conditions={"nothink_flag": 1.0}))
    assert recs[0]["keep"], recs[0]["drop"]
    row = recs[0]["rows"][0]
    assert calls == [False] and requested_mode(row["messages"]) is False
    assert row["meta"]["reasoning_lang"] is None and row["meta"]["thinking_level"] == "no_think"
    # shares: every condition occurs, deterministic per (item, seed)
    plans = [bridge.plan_condition(f"i{k}", "pl", 1, other_input=0.6) for k in range(400)]
    assert plans == [bridge.plan_condition(f"i{k}", "pl", 1, other_input=0.6) for k in range(400)]
    got = {c: sum(p["condition"] == c for p in plans) for c in bridge.CONDITIONS}
    assert all(v > 0 for v in got.values()) and 150 < got["free"] < 250, got
    others = [p["instructed"] for p in plans if p["condition"] == "instr_other"]
    assert "pl" in others and set(others) - {"pl"} <= set(bridge.OTHER_LANGS)
    assert not {"hr", "mt", "no", "sk"} & set(bridge.OTHER_LANGS)


def test_langcheck_confusable_groups():
    from oellm_autoexp.traces.synth import langcheck

    no = "Hei, jeg trenger litt hjelp igjen. Hva gjør jeg nå? Det blir mye arbeid, og jeg vet ikke hvordan jeg fikser det."
    da = "Hej, jeg har brug for lidt hjælp igen. Hvad gør jeg nu? Det bliver meget arbejde, og jeg ved ikke hvordan."
    sk = "Dobrý deň, potrebujem pomoc. Som veľmi unavený a neviem, ako to mám urobiť, keď to nie je jasné."
    cs = "Dobrý den, potřebuji pomoc. Jsem velmi unavený a nevím, jak to mám udělat, když to není jasné."
    hr = "Bok, trebam pomoć oko ovoga. Što mislite, kako ću to riješiti? Također me zanima koliko će to koštati."
    sl = "Živjo, prosim za pomoč. Kaj mislite, kako bi to lahko rešil? Zelo me zanima tudi, koliko bo to stalo."
    mt = "Dan il-perċentwali hawn taħt ġejjin minn stħarriġ żgħir fost l-istudenti tal-università għal din is-sena."
    assert langcheck.refine(no, "no") == "no" and langcheck.refine(da, "no") == "da"
    assert langcheck.refine(sk, "sk") == "sk" and langcheck.refine(cs, "sk") == "cs"
    assert langcheck.refine(hr, "hr") == "hr" and langcheck.refine(sl, "hr") == "sl"
    assert langcheck.refine(mt, "mt") == "mt" and langcheck.refine("Hello there friend", "mt") is None

    class Judge(Fake):
        pass

    j = Judge(lambda msgs, think, effort, key: ("no", ""))
    v = run(langcheck.check_lang("Ja ja det er fint og bra og godt", "no", judge=j))
    assert v[0] in ("ok", "wrong")
    assert run(langcheck.check_lang(da, "no"))[0] == "wrong"
    assert run(langcheck.check_lang(no, "no"))[0] == "ok"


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
    rej = recs[0]["rows"][0]           # the conversation up to the failing turn + its failed answer
    assert [m["role"] for m in rej["messages"]] == ["user", "assistant"] and rej["meta"]["turns"] == 1
    assert len(rej["meta"]["constraint_specs"]) == 1 and rej["meta"]["constraint_specs"][0]["type"]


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
