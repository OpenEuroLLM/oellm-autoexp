"""SpecGenerator grounding + reasoning-language options (cool2t_items.md §8.5, synthetic_data.md §1.4): the
ungrounded follow-up style is remapped at write time, prompts that invent an earlier chat are rewritten once or
dropped, bridge options reach bridge.run, every kept row records reasoning_lang / instructed_reasoning_lang."""

from __future__ import annotations

import json

import pytest

from synthgen_helpers import write_client_config

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen.generators.spec import (PRIOR_CONTEXT, UNGROUNDED_STYLES, SpecGenerator,
                                                    SpecGeneratorConfig, writer_prompt, written_style)

SPEC = {"kind": "nothink", "task": "howto", "task_desc": "asks for step-by-step instructions",
        "domain": "home and garden", "topic": "balcony gardening", "persona": "a retiree who is in a hurry",
        "style": UNGROUNDED_STYLES[0], "length": "short"}
ANSWER = ("Water the basil in the morning, give it afternoon shade and pinch off the flowers so the plant keeps "
          "producing leaves. Use a pot with drainage holes.")


def test_style_remap_and_prior_regex():
    it = {"id": "spec/nothink/1/5", "lang": "en", "spec": SPEC}
    st = written_style(it)
    assert st not in UNGROUNDED_STYLES and st == written_style(dict(it))          # deterministic per item
    assert UNGROUNDED_STYLES[0] not in writer_prompt(it) and "FIRST message" in writer_prompt(it)
    keep = {**it, "spec": {**SPEC, "style": "a direct question"}}
    assert written_style(keep) == "a direct question"
    for t in ("Following up on our conversation last week, can you ...", "As we discussed, the plan is ...",
              "In your previous answer you said ...", "Picking up where we left off: ..."):
        assert PRIOR_CONTEXT.search(t), t
    for t in ("The last time I went to Spain it rained.", "My previous job was in sales.",
              "Following the recipe, I added salt.", "We talked to the landlord yesterday."):
        assert not PRIOR_CONTEXT.search(t), t


def _items(tmp_path, n=3, mode="nothink", lang="en", prompt_spec=SPEC):
    items = tmp_path / "items.jsonl"
    rows = [{"id": f"spec/{mode}/1/{k}", "lang": lang, "source": "spec_v1", "spec": {**prompt_spec, "kind": mode}}
            for k in range(n)]
    items.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return items


def _plan(tmp_path, cc, items, **gen):
    return sp.plan_from_dict({
        "seed": 3, "out_root": str(tmp_path / "gen"), "client_config": str(cc),
        "sources": {"s": {"class_name": "JsonlSource", "paths": [str(items)]}},
        "tasks": [{"name": "t", "category": "nothink", "part": "A", "source": "s", "target": 3,
                   "generator": {"class_name": "SpecGenerator", "teacher": "fake", "aux_teacher": "fake_nothink",
                                 **gen}}]})


@pytest.mark.parametrize("stubborn", [False, True])
def test_prior_context_rewrite_or_drop(tmp_path, fake_server, stubborn):
    def policy(body):
        last = str((body.get("messages") or [{}])[-1].get("content") or "")
        if last.startswith("Write one realistic message"):
            if "there is NO earlier conversation" in last and not stubborn:
                return {"content": "I am going away for a week and I would like to know how I can keep the basil "
                                   "plants on my balcony healthy while it is very hot. What should I do?"}
            return {"content": "Following up on our earlier chat: the basil plants on the balcony are in the sun "
                               "all day and the leaves turn yellow. What is the best way to keep them healthy?"}
        return {"content": ANSWER}

    _srv, url = fake_server(policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = _plan(tmp_path, cc, _items(tmp_path), mode="nothink", augment_frac=0.0)
    recs = sp.run_task(plan, plan.tasks[0], n=3, concurrency=2)
    assert len(recs) == 3
    if stubborn:
        assert all(r["drop"] == ["prompt_prior_context"] for r in recs)
    else:
        assert all(r["keep"] for r in recs), [r["drop"] for r in recs]
        assert all(r["meta"]["style_written"] not in UNGROUNDED_STYLES for r in recs)
        assert all(r["rows"][0]["meta"]["instructed_reasoning_lang"] is None for r in recs)


def test_bridge_options_validated_and_forwarded(tmp_path, fake_server):
    with pytest.raises(ValueError, match="unknown option"):
        SpecGenerator(SpecGeneratorConfig(mode="bridge", bridge={"nope": 1})).validate()
    SpecGenerator(SpecGeneratorConfig(mode="bridge", bridge={"conditions": {"free": 1.0}, "retries": 0})).validate()
    de_prompt = "Wie kann ich im Winter zu Hause Energie sparen, ohne dass es in der Wohnung zu kalt wird?"
    de_answer = ("Sie können die Heizung nachts etwas herunterdrehen und die Fenster gut abdichten, damit die Wärme "
                 "in der Wohnung bleibt.")
    de_reason = ("Der Benutzer fragt nach Energiesparen. Ich werde ein paar Tipps auf Deutsch geben, damit die "
                 "Wohnung warm bleibt und die Heizkosten sinken, und das ist nicht schwer.")

    def policy(body):
        last = str((body.get("messages") or [{}])[-1].get("content") or "")
        if last.startswith("Write one realistic message"):
            return {"content": de_prompt}
        return {"content": de_answer, "reasoning": de_reason}

    _srv, url = fake_server(policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = _plan(tmp_path, cc, _items(tmp_path, mode="bridge", lang="de"), mode="bridge",
                 bridge={"conditions": {"instr_other": 1.0}, "other_input": 1.0, "instr_system": 1.0})
    recs = sp.run_task(plan, plan.tasks[0], n=3, concurrency=2)
    assert all(r["keep"] for r in recs), [r["drop"] for r in recs]
    for r in recs:
        row = r["rows"][0]
        assert row["messages"][0]["role"] == "system" and "German" in row["messages"][0]["content"]
        assert row["meta"]["instructed_reasoning_lang"] == "de" and row["meta"]["reasoning_lang"] == "de"
        assert r["meta"]["reasoning_condition"] == "instr_other"
