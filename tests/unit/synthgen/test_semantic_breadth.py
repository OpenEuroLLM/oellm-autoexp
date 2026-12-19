"""The semantic-breadth probe script (scripts/posttrain/traces/semantic_breadth.py; semantic_breadth.md): snippet
cutting, prompt extraction, the occupancy extrapolation, and probe items."""

import gzip
import json

import semantic_breadth as sb  # scripts/posttrain/traces (on sys.path via synthgen_helpers)
import yaml


def test_snippet_cutter():
    text = "\n\n".join(["Intro words " * 30, "| a | b |\n| 1 | 2 |\n| 3 | 4 |", "Body text here " * 40,
                        "More prose follows " * 40])
    sn = sb.cut_snippets("d1", text, words=60, min_words=40, per_doc=2)
    assert 1 <= len(sn) <= 2 and all(len(s["text"].split()) == 60 for s in sn)
    assert all("|" not in s["text"] for s in sn) and sn[0]["id"] == "d1#0"


def test_prompt_extraction_and_langs():
    assert sb.prompt_of({"prompt": "Find x.\n\nPlease reason step by step, and put your final answer within "
                                   "\\boxed{}."}) == "Find x."
    assert sb.prompt_of({"turns": ["first", "second"]}) == "first"
    assert sb.prompt_of({"rows": [{"messages": [{"role": "user", "content": "hi"}]}]}) == "hi"
    assert sb.prompt_of({"keep": False, "meta": {"written_prompt": "w"}}) == "w"
    assert sb.lang_of({"meta": {"language": "German"}}) == "de" and sb.lang_of({"meta": {"lang": "fr"}}) == "fr"


def test_occupancy_model():
    none = sb.occupancy(1000, 10, 0.0)
    assert none["redundant_share"] == 0.0 and none["per_combo"] == 100
    few = sb.occupancy(1000, 1000, 0.01)                 # one item per combination: no redundancy
    assert few["redundant_share"] < 0.01
    many = sb.occupancy(10_000_000, 19_200, 0.01)        # 520 per combination over ~100 types
    assert many["types"] == 100 and many["redundant_share"] > 0.75


def test_probe_items(tmp_path):
    items = tmp_path / "items.jsonl.gz"
    spec = {"kind": "nothink", "task": "explain", "task_desc": "d", "domain": "cooking", "topic": "spices",
            "persona": "a chef who is in a hurry", "style": "a direct question", "length": "short"}
    with gzip.open(items, "wt") as fh:
        for k in range(10):
            fh.write(json.dumps({"id": f"spec/nothink/1/{k}", "lang": "en", "spec": spec}) + "\n")
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"probe": {"items": str(items), "n_random": 4, "per_combo": 3,
                                             "combos": [["howto", "travel", "packing light"]]}}))
    its = sb.probe_items(sb.load_config(str(cfg)))
    assert [i["set"] for i in its] == ["random"] * 4 + ["combo"] * 3
    assert all(i["spec"]["task"] == "howto" and i["spec"]["topic"] == "packing light" for i in its[4:])
    assert its[4]["id"].endswith("/combo0") and its[0]["spec"]["task"] == "explain"
