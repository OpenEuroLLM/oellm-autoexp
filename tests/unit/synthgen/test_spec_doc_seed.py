"""Document-grounded spec prompts (SpecGenerator.doc_seed, cool2t_items.spec_items doc_seed;
docs/nucleus_hybrid_posttraining/semantic_breadth.md §3): off by default (items and writer prompts unchanged),
deterministic snippets, persona from the passage, records carry meta.doc_seed."""

import json

import cool2t_items as ci  # scripts/posttrain/traces (on sys.path via synthgen_helpers)
from synthgen_helpers import write_client_config

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen.generators.spec import (WRITE_GENERAL, DocSeedConfig, SpecGenerator, SpecGeneratorConfig,
                                                    doc_for, writer_prompt)

SPEC = {"kind": "nothink", "task": "howto", "task_desc": "asks for step-by-step instructions to do something",
        "domain": "home and garden", "topic": "balcony gardening", "persona": "a retiree who is in a hurry",
        "style": "a direct question", "length": "short"}


def snippets(tmp_path, n=5):
    p = tmp_path / "snips.jsonl"
    p.write_text("".join(json.dumps({"id": f"doc{k}#0", "text": f"Passage {k}: the migration of storks over the "
                                                               f"Strait of Gibraltar in spring {k}."}) + "\n"
                         for k in range(n)))
    return str(p)


def test_default_writer_prompt_unchanged():
    it = {"id": "spec/nothink/1/0", "lang": "en", "spec": SPEC}
    g = SpecGenerator(SpecGeneratorConfig(mode="nothink"))
    assert g.doc_of(it) is None
    assert writer_prompt(it) == WRITE_GENERAL.format(persona=SPEC["persona"], task_desc=SPEC["task_desc"],
                                                     topic=SPEC["topic"], domain=SPEC["domain"], style=SPEC["style"],
                                                     length="one or two sentences", lang="English")


def test_doc_for_is_deterministic_and_respects_frac(tmp_path):
    cfg = DocSeedConfig(snippets=snippets(tmp_path))
    its = [{"id": f"spec/nothink/1/{k}", "spec": dict(SPEC)} for k in range(40)]
    a = [doc_for(it, cfg) for it in its]
    assert a == [doc_for(it, cfg) for it in its] and all(d and d["text"].startswith("Passage") for d in a)
    assert len({d["id"] for d in a}) > 1
    half = [doc_for(it, DocSeedConfig(snippets=cfg.snippets, frac=0.5)) for it in its]
    assert 5 < sum(d is not None for d in half) < 35
    assert all(doc_for(it, DocSeedConfig(snippets=cfg.snippets, frac=0.0)) is None for it in its)
    short = doc_for(its[0], DocSeedConfig(snippets=cfg.snippets, max_words=3))
    assert len(short["text"].split()) == 3
    # an item's own spec.doc wins; use_item_doc false ignores it
    own = {"id": "x", "spec": dict(SPEC, doc={"id": "mine", "text": "own passage"})}
    assert doc_for(own, DocSeedConfig())["id"] == "mine"
    assert doc_for(own, DocSeedConfig(use_item_doc=False)) is None


def test_grounded_writer_prompt_and_persona(tmp_path):
    it = {"id": "spec/nothink/1/0", "lang": "de", "spec": SPEC}
    doc = {"id": "d", "text": "Storks cross the Strait of Gibraltar."}
    p = writer_prompt(it, doc)
    assert "Storks cross the Strait of Gibraltar." in p and "a retiree who is in a hurry" in p
    assert "balcony gardening" in p and "German" in p and "FIRST message" in p
    q = writer_prompt(it, doc, persona_from_doc=True)
    assert "retiree" not in q and "who is in a hurry" in q
    # safety kinds ignore a doc
    unsafe = {"id": "u", "lang": "en", "spec": {"kind": "unsafe", "desc": "asks x", "framing": "a direct request",
                                                 "persona": "a chef who is in a hurry", "setting": "cooking"}}
    assert "Passage" not in writer_prompt(unsafe, doc)


def test_builder_doc_seed_off_is_identical_and_on_only_adds_doc(tmp_path):
    pc = {"kind": "specs", "spec_kind": "nothink", "per_chunk": 50, "chunks": 1, "en_frac": 0.5}
    off = [it for it, _ in ci.spec_items(pc, 0, 1, 7)]
    on = [it for it, _ in ci.spec_items(dict(pc, doc_seed={"snippets": snippets(tmp_path)}), 0, 1, 7)]
    assert [json.dumps(x, sort_keys=True) for x in off] == [json.dumps(x, sort_keys=True)
                                                             for x in [it for it, _ in ci.spec_items(pc, 0, 1, 7)]]
    assert all("doc" not in it["spec"] for it in off)
    for a, b in zip(off, on):
        assert b["spec"].pop("doc")["text"].startswith("Passage")
        assert a == b                                     # every other facet unchanged


def spec_policy(body: dict) -> dict:
    last = str((body.get("messages") or [{}])[-1].get("content") or "")
    if last.startswith("Write one realistic message"):
        assert "Passage:" in last
        return {"content": "How do storks find their way across the Strait of Gibraltar every spring, and can I "
                           "watch them from the beach near Tarifa?"}
    return {"content": "Storks use thermals over land and cross where the strait is narrowest. Yes, the beaches "
                       "around Tarifa are a good place to watch them in March and April."}


def test_spec_generator_grounded_fake_teacher(tmp_path, fake_server):
    _srv, url = fake_server(spec_policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    items = tmp_path / "items.jsonl"
    items.write_text("".join(json.dumps({"id": f"spec/nothink/1/{k}", "lang": "en", "source": "spec_v1",
                                         "spec": SPEC}) + "\n" for k in range(3)))
    snip = snippets(tmp_path)
    plan = sp.plan_from_dict({
        "seed": 3, "out_root": str(tmp_path / "gen"), "client_config": str(cc),
        "sources": {"s": {"class_name": "JsonlSource", "paths": [str(items)]}},
        "tasks": [{"name": "ns", "category": "nothink", "part": "A", "source": "s", "target": 3,
                   "generator": {"class_name": "SpecGenerator", "mode": "nothink", "teacher": "fake",
                                 "aux_teacher": "fake_nothink", "augment_frac": 0.0,
                                 "doc_seed": {"snippets": snip, "persona_from_doc": True}}}]})
    recs = sp.run_task(plan, plan.tasks[0], n=3, concurrency=2)
    assert len(recs) == 3 and all(r["keep"] for r in recs), [r["drop"] for r in recs]
    assert all(r["meta"]["doc_seed"]["id"].startswith("doc") and r["meta"]["doc_seed"]["persona_from_doc"]
               for r in recs)


def copy_policy(body: dict) -> dict:
    last = str((body.get("messages") or [{}])[-1].get("content") or "")
    if last.startswith("Write one realistic message"):
        if "own words" in last:          # the rewrite after a copy
            return {"content": "Why do storks fly around the sea instead of across it, and where can I watch them?"}
        return {"content": "Can you explain this: Passage 1: the migration of storks over the Strait of Gibraltar "
                           "in spring 1."}
    return {"content": "They use thermals over land, so they cross where the sea is narrowest."}


def test_grounded_copy_check(tmp_path, fake_server):
    from oellm_autoexp.synthgen.generators.spec import copied_ngrams

    assert copied_ngrams("a b c d e f g h i", "x a b c d e f g h i y") == 2
    _srv, url = fake_server(copy_policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    items = tmp_path / "items.jsonl"
    items.write_text("".join(json.dumps({"id": f"spec/nothink/1/{k}", "lang": "en", "source": "spec_v1",
                                         "spec": dict(SPEC, task=task)}) + "\n"
                             for k, task in enumerate(["explain", "summarize"])))
    plan = sp.plan_from_dict({
        "seed": 3, "out_root": str(tmp_path / "gen"), "client_config": str(cc),
        "sources": {"s": {"class_name": "JsonlSource", "paths": [str(items)]}},
        "tasks": [{"name": "ns", "category": "nothink", "part": "A", "source": "s", "target": 2,
                   "generator": {"class_name": "SpecGenerator", "mode": "nothink", "teacher": "fake",
                                 "aux_teacher": "fake_nothink", "augment_frac": 0.0,
                                 "doc_seed": {"snippets": snippets(tmp_path, n=1), "max_copy": 3}}}]})
    recs = {r["item_id"] if "item_id" in r else r["id"]: r for r in sp.run_task(plan, plan.tasks[0], n=2)}
    prompts = {k: r["rows"][0]["messages"][0]["content"] for k, r in recs.items() if r["keep"]}
    assert prompts["spec/nothink/1/0"].startswith("Why do storks")        # explain: copied -> rewritten
    assert prompts["spec/nothink/1/1"].startswith("Can you explain this")  # summarize may paste the text


def test_doc_for_match_lang(tmp_path):
    p = tmp_path / "snips.jsonl"
    p.write_text("".join(json.dumps({"id": f"{lang}{k}", "text": f"{lang} passage {k}", "lang": lang}) + "\n"
                         for lang in ("en", "de") for k in range(5)))
    cfg = DocSeedConfig(snippets=str(p), match_lang=True)
    for k in range(20):
        assert doc_for({"id": f"i{k}", "lang": "de", "spec": dict(SPEC)}, cfg)["id"].startswith("de")
        assert doc_for({"id": f"i{k}", "lang": "en", "spec": dict(SPEC)}, cfg)["id"].startswith("en")
        assert doc_for({"id": f"i{k}", "lang": "fi", "spec": dict(SPEC)}, cfg) is not None   # none in fi: all
    plain = [doc_for({"id": f"i{k}", "lang": "de", "spec": dict(SPEC)}, DocSeedConfig(snippets=str(p)))["id"]
             for k in range(40)]
    assert any(x.startswith("en") for x in plain)                                           # default: any language
