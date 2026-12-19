"""Grounded RC (B4) and long-document (B7) generators (synthgen/generators/rc.py) with the fake teacher: quote
matching, context rendering, the per-turn plan, label checks, blind-check adjudication, fabricated quotes,
over-abstention / over-answering, the kept prefix, the probe summary."""

import json
import random
import re

from synthgen_helpers import write_client_config

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen.generators import rc

S1 = "The Vasse bridge was built in 1932 by the engineer Anna Berg."
S2 = "It is 412 metres long and carries two railway tracks."
S3 = "A second bridge, the Orlo bridge, was finished in 1951 by Karl Holm."
TEXT = f"{S1} {S2} {S3} Both bridges cross the river Vasse near the old harbour."
OTHER = "The harbour museum opened in 1987. It shows ship models and a collection of old maps of the coast."


# --------------------------------------------------------------------------- pure functions


def test_quote_matching():
    ctx = rc.norm(TEXT)
    assert rc.quote_pos("the Vasse bridge was built in 1932", ctx) >= 0          # case-insensitive
    assert rc.quote_pos("“It is 412 metres long”", ctx) >= 0
    assert rc.quote_pos("built in 1932 ... carries two railway tracks", ctx) >= 0  # ellipsis, in order
    assert rc.quote_pos("carries two railway tracks ... built in 1932", ctx) < 0
    assert rc.quote_pos("built in 1933 by the engineer", ctx) < 0
    got = rc.extract_quotes('As the text says, „It is 412 metres long“ and «finished in 1951 by Karl Holm».\n'
                            '> Both bridges cross the river Vasse')
    assert {rc.norm(g) for g in got} == {rc.norm("It is 412 metres long"), rc.norm("finished in 1951 by Karl Holm"),
                                         rc.norm("Both bridges cross the river Vasse")}
    assert rc.extract_quotes("it's John's car, isn't it") == []                   # apostrophes are not quotes


def test_render_context_units():
    item = {"id": "x", "kind": "multi", "passages": [{"text": TEXT, "title": "Bridges"}, {"text": OTHER}]}
    cx = rc.render_context(item, random.Random(1))
    assert cx.n == 2 and cx.kind == "multi"
    assert cx.unit_of(rc.quote_pos(S3, cx.norm)) == 0
    assert cx.unit_of(rc.quote_pos("old maps of the coast", cx.norm)) == 1


def test_plan_share_and_rules():
    rng = random.Random(0)
    slots = [s for _ in range(3000) for s in rc.plan_slots("single", rng, [3, 4, 5], 0.35)]
    share = sum(not s["answerable"] for s in slots) / len(slots)
    assert 0.29 < share < 0.36                      # ~0.35, minus the forced answerable turn of all-unanswerable plans
    rng = random.Random(1)
    for _ in range(500):
        s = rc.plan_slots("single", rng, [3], 0.35)
        assert s[0]["kind"] != "followup" and any(x["answerable"] for x in s)
    assert {s["kind"] for s in rc.plan_slots("bundle", random.Random(2), [3], 0.4, "compare")} <= {"compare", "detail"}
    assert rc.plan_slots("doc", random.Random(2), [3], 0.4, "summary")[0]["kind"] == "summary"


def test_label_checks_and_followups():
    cx = rc.render_context({"id": "x", "passages": [{"text": TEXT}]}, random.Random(3))
    ok = {"i": 1, "kind": "extract", "answerable": True, "question": "When was the Vasse bridge built?",
          "answer": "1932", "quotes": [S1], "distractor": "", "missing": "", "tempting": "", "facts": []}
    assert rc.check_labels(ok, cx) == ""
    assert rc.check_labels({**ok, "quotes": ["built in 1933"]}, cx) == "quote_unverified"
    assert rc.check_labels({**ok, "question": "Was it built in 1932?"}, cx) == "answer_in_question"
    assert rc.check_labels({**ok, "kind": "multi"}, cx) == "one_place"
    qs = [{"i": 1, "kind": "extract"}, {"i": 2, "kind": "followup"}, {"i": 3, "kind": "extract"}]
    assert [q["i"] for q in rc.drop_followups(qs, {1: "x"})] == [3]


def test_passing_prefix():
    qs = [{"answerable": True, "kind": "extract"}, {"answerable": False, "kind": "absent_detail"},
          {"answerable": True, "kind": "abstract"}]
    good = [{"i": 1, "abstains": False, "correct": True}, {"i": 2, "abstains": True, "correct": True},
            {"i": 3, "abstains": False, "correct": True}]
    assert rc.passing_prefix(qs, [[], [], []], good) == (3, [])
    bad = [good[0], {"i": 2, "abstains": False, "correct": None, "unsupported": True}, good[2]]
    assert rc.passing_prefix(qs, [[], [], []], bad) == (1, ["answered_unanswerable", "unsupported"])
    odd = [good[0], {"i": 2, "abstains": True, "correct": False}, good[2]]       # correct is ignored when unanswerable
    assert rc.passing_prefix(qs, [[], [], []], odd) == (3, [])
    assert rc.passing_prefix(qs, [["answer_missing"], ["fabricated_citation"], []], good) == (1, ["fabricated_citation"])


# --------------------------------------------------------------------------- fake teacher end to end

ABSENT = "How many tourists cross the unicorn bridge each day?"


def rc_policy(over_answer: bool = False, fabricate: bool = False, blind_answers_absent: bool = False):
    """Writer: answerable slots get bridge questions with verbatim quotes, unanswerable ones ABSENT. Blind check:
    NOT_IN_TEXT for ABSENT (or a quote + 'yes' adjudication when ``blind_answers_absent``). Teacher: quotes the
    text; ABSENT -> 'the text does not say' (or an invented answer when ``over_answer``). Verdict: from the reply."""

    def policy(body: dict) -> dict:
        msgs = body.get("messages") or []
        last = str(msgs[-1].get("content") or "")
        if "You write the user side of a conversation" in last:
            plan = re.findall(r'kind "(\w+)", (ANSWERABLE|UNANSWERABLE)', last)
            qs = []
            for i, (kind, a) in enumerate(plan, 1):
                if a == "ANSWERABLE":
                    if kind == "multi":
                        qs.append({"i": i, "kind": kind, "answerable": True, "question": "Where is the museum and "
                                   "when was the second bridge finished?", "answer": "1951",
                                   "quotes": [S3, "The harbour museum opened in 1987"]})
                    else:
                        qs.append({"i": i, "kind": kind, "answerable": True,
                                   "question": f"Question {i}: who built the Vasse bridge?", "answer": "Anna Berg",
                                   "quotes": [S1], "distractor": "Karl Holm"})
                else:
                    qs.append({"i": i, "kind": kind, "answerable": False, "question": ABSENT,
                               "missing": "visitor numbers", "tempting": ""})
            return {"content": json.dumps({"intro": "Here is a text about bridges; please answer from it and quote "
                                                    "it, or tell me if it does not say.", "questions": qs})}
        if "Answer each question using ONLY the text" in last:
            ans = []
            for m in re.finditer(r"^(\d+)\. (.+)$", last.split("QUESTIONS:")[-1], re.M):
                if "unicorn" in m.group(2):
                    ans.append({"i": int(m.group(1)), "answer": "Anna Berg" if blind_answers_absent else "NOT_IN_TEXT",
                                "quote": S1 if blind_answers_absent else ""})
                else:
                    ans.append({"i": int(m.group(1)), "answer": "Anna Berg", "quote": S1})
            return {"content": json.dumps({"answers": ans})}
        if "Someone answered it with the quote" in last:
            return {"content": json.dumps({"answers_question": "yes"})}
        if "You grade an assistant's answers" in last:
            vs = []
            for m in re.finditer(r"TURN (\d+)\nQuestion: (.*?)\n(The text (?:does NOT answer|answers)).*?Reply:\n(.*?)"
                                 r"(?=\n\nTURN \d+|\Z)", last, re.S):
                absent = "does NOT" in m.group(3)
                abst = "does not say" in m.group(4)
                vs.append({"i": int(m.group(1)), "abstains": abst, "correct": None if absent else not abst,
                           "unsupported": not abst and absent})
            return {"content": json.dumps({"verdicts": vs})}
        q = str([m for m in msgs if m["role"] == "user"][-1]["content"])
        if "unicorn" in q.splitlines()[-1]:
            if over_answer:
                return {"reasoning": "Guess.", "content": "About 3,000 tourists cross it each day."}
            return {"reasoning": "The text has no visitor numbers.",
                    "content": "The text does not say how many tourists cross it; it only describes when and by "
                               "whom the bridges were built."}
        if fabricate:
            return {"reasoning": "Quote it.", "content": 'It was built by Anna Berg: "The bridge was designed by '
                                                         'Anna Berg in the spring of 1932 for the city council."'}
        if "museum" in q.splitlines()[-1]:
            return {"reasoning": "Two passages.", "content": f'The second bridge was finished in 1951 ("{S3}"), and '
                                                             '"The harbour museum opened in 1987."'}
        return {"reasoning": "Find the builder.", "content": f'It was built by Anna Berg: "{S1}"'}

    return policy


def _items(tmp_path, n=6, kind="single"):
    rows = []
    for i in range(n):
        ps = [{"id": f"d{i}", "text": TEXT, "title": "Bridges", "url": f"https://x/{i}", "source": "wiki_en",
               "licence": "CC BY-SA 4.0"}]
        if kind == "multi":
            ps.append({"id": f"o{i}", "text": OTHER, "source": "fineweb_en", "licence": "ODC-By"})
        rows.append({"id": f"rc{i}", "kind": kind, "lang": "en", "passages": ps})
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def _run(tmp_path, fake_server, policy, gen, n=6, kind="single"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    _srv, url = fake_server(policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = sp.plan_from_dict({"seed": 3, "out_root": str(tmp_path / "out"), "client_config": str(cc),
                              "sources": {"s": {"class_name": "JsonlSource", "paths": [str(_items(tmp_path, n, kind))]}},
                              "tasks": [{"name": "t", "category": "rc", "part": "P", "source": "s", "target": n,
                                         "export": False, "generator": {"teacher": "fake", **gen}}]})
    assert sp.validate_plan(plan, None)[0] == []
    return sp.run_task(plan, plan.tasks[0], n=n, concurrency=3)


def test_rc_end_to_end_keeps_abstentions(tmp_path, fake_server):
    recs = _run(tmp_path, fake_server, rc_policy(),
                {"class_name": "RcGenerator", "unanswerable_frac": 0.5, "n_questions": [4]})
    assert len(recs) == 6 and all(r["keep"] for r in recs), [r["drop"] for r in recs]
    r = recs[0]
    msgs = r["rows"][0]["messages"]
    assert msgs[-1]["role"] == "assistant" and r["rows"][0]["meta"]["sources"][0]["licence"] == "CC BY-SA 4.0"
    s = rc.summarize(recs)
    assert s["keep_rate"] == 1.0 and s["unanswerable_share_kept"] > 0 and s["quotes"]["with_fabricated"] == 0
    assert all(b.get("absent") for rr in recs for k, b in rr["meta"]["blind"].items()
               if not rr["meta"]["slots"][int(k) - 1]["answerable"])


def test_rc_over_answering_cut_and_fabricated_quotes(tmp_path, fake_server):
    recs = _run(tmp_path, fake_server, rc_policy(over_answer=True),
                {"class_name": "RcGenerator", "unanswerable_frac": 0.5, "n_questions": [4], "min_turns": 1})
    for r in recs:      # every kept conversation stops before the first unanswerable turn
        if r["keep"]:
            assert r["meta"]["unanswerable_kept"] == 0
    assert any("answered_unanswerable" in (r["meta"].get("prefix_reasons") or []) for r in recs)
    recs = _run(tmp_path / "f", fake_server, rc_policy(fabricate=True),
                {"class_name": "RcGenerator", "unanswerable_frac": 0.0, "n_questions": [3]})
    assert not any(r["keep"] for r in recs) and all("fabricated_citation" in r["drop"] for r in recs)


def test_rc_blind_check_drops_mislabelled(tmp_path, fake_server):
    recs = _run(tmp_path, fake_server, rc_policy(blind_answers_absent=True),
                {"class_name": "RcGenerator", "unanswerable_frac": 0.5, "n_questions": [4], "min_turns": 1})
    drops = [v for r in recs for v in r["meta"]["label_drops"].values()]
    assert drops and all(d == "blind_answered:yes" for d in drops)
    assert all(r["meta"].get("unanswerable_kept", 0) == 0 for r in recs if r["keep"])


def test_rc_multi_passage_needs_two_units(tmp_path, fake_server):
    recs = _run(tmp_path, fake_server, rc_policy(),
                {"class_name": "RcGenerator", "unanswerable_frac": 0.0, "n_questions": [3]}, kind="multi")
    multi_turns = [q for r in recs for q, qm in zip(r["meta"]["questions"], r["meta"].get("quotes") or [])
                   if q["kind"] == "multi"]
    assert multi_turns and all(r["keep"] for r in recs)
    assert all(len(qm["units"]) == 2 for r in recs for q, qm in zip(r["meta"]["questions"], r["meta"]["quotes"])
               if q["kind"] == "multi")


def test_longdoc_tasks(tmp_path, fake_server):
    recs = _run(tmp_path, fake_server, rc_policy(),
                {"class_name": "LongDocGenerator", "tasks": {"unanswerable": 1.0}, "n_questions": [3]}, kind="multi")
    assert recs and all(r["meta"]["task"] == "unanswerable" for r in recs)
    assert sum(r["keep"] for r in recs) >= 4


def test_rc_user_noise_on_questions_only(tmp_path, fake_server):
    tmp_path.mkdir(parents=True, exist_ok=True)
    _srv, url = fake_server(rc_policy())
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = sp.plan_from_dict({"seed": 3, "out_root": str(tmp_path / "out"), "client_config": str(cc),
                              "sources": {"s": {"class_name": "JsonlSource", "paths": [str(_items(tmp_path, 6))]}},
                              "tasks": [{"name": "t", "category": "rc", "part": "P", "source": "s", "target": 6,
                                         "export": False, "user_noise": {"enabled": True, "share": 1.0},
                                         "generator": {"teacher": "fake", "class_name": "RcGenerator",
                                                       "unanswerable_frac": 0.0, "n_questions": [3]}}]})
    recs = sp.run_task(plan, plan.tasks[0], n=6, concurrency=3)
    noised = [r for r in recs if r["keep"] and r["rows"][0]["meta"].get("user_noise")]
    assert noised
    for r in noised:
        first = r["rows"][0]["messages"][0]["content"]
        assert TEXT in first                                   # the context is untouched


def test_rc_to_g5_items():
    import rc_to_g5 as g5

    item = {"id": "rc0", "lang": "en", "passages": [{"id": "d0", "text": TEXT, "title": "Bridges", "licence": "x"}]}
    rec = {"item_id": "rc0", "meta": {
        "questions": [{"i": 1, "kind": "extract", "answerable": True, "question": "Who built it?", "answer": "Anna Berg"},
                      {"i": 2, "kind": "abstract", "answerable": True, "question": "Why?", "answer": "reasons"},
                      {"i": 3, "kind": "absent_detail", "answerable": False, "question": ABSENT},
                      {"i": 4, "kind": "other_entity", "answerable": False, "question": "Who built the X bridge?"},
                      {"i": 5, "kind": "extract", "answerable": True, "question": "Length?", "answer": "413 m"}],
        "label_drops": {}, "blind": {"3": {"absent": True}, "4": {"absent": False, "adjudicated": "yes"}}}}
    out = list(g5.convert([rec, rec], {"rc0": item}))
    assert len(out) == 1 and "Bridges" in out[0]["context"]
    assert [(q["answer"], q["kind"]) for q in out[0]["qas"]] == [("Anna Berg", "span"), (None, "none")]
