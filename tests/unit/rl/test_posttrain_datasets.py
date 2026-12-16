"""scripts/posttrain/data: registry sanity, row preparation, OASST trees, identity templates."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pd = _load("posttrain_data", "scripts/posttrain/data/posttrain_data.py")
ident = _load("make_identity", "scripts/posttrain/data/make_identity.py")


def test_registry_is_consistent():
    entries = pd.load_registry()
    for e in entries:
        assert e["revision"] and e["licence"] and e["licence_evidence"], e["name"]
        if e["decision"] in ("exclude", "needs_legal", "eval_only"):
            assert e.get("reason"), f"{e['name']}: a non-built decision needs a reason"
        if e["decision"] in pd.BUILD_DECISIONS and e.get("build", True) and not e.get("generated"):
            assert len(e["revision"]) == 40, f"{e['name']}: pin the full HF sha"
            # anneal_text: built by scripts/posttrain/anneal/collect/collect_sources.py, not by posttrain_data.py
            assert e["kind"] in pd.KIND_DIR or e["kind"] == "anneal_text", e["name"]
            if e["kind"] == "rl":
                assert e.get("adapter"), e["name"]
    # nothing non-commercial is built
    assert not [e["name"] for e in entries if "nc" in str(e["licence"]).lower().split("-")
                and e["decision"] in pd.BUILD_DECISIONS]


def test_oasst_tree_best_path():
    rows = [
        {"message_id": "r", "parent_id": None, "role": "prompter", "text": "Hi?", "message_tree_id": "r", "lang": "en"},
        {"message_id": "a1", "parent_id": "r", "role": "assistant", "text": "worse", "rank": 1},
        {"message_id": "a0", "parent_id": "r", "role": "assistant", "text": "best", "rank": 0},
        {"message_id": "p2", "parent_id": "a0", "role": "prompter", "text": "More?", "rank": None},
        {"message_id": "a2", "parent_id": "p2", "role": "assistant", "text": "sure", "rank": 0, "deleted": True},
    ]
    convs = list(pd.oasst_conversations(rows))
    assert len(convs) == 1
    assert [m["content"] for m in convs[0]["messages"]] == ["Hi?", "best", "More?"]


def test_prepare_row_and_selection():
    e = {"format": "xlam"}
    row = pd.prepare_row(e, {"id": 40000, "query": "Weather in Rome?",
                             "tools": json.dumps([{"name": "weather", "parameters": {}}]),
                             "answers": json.dumps([{"name": "weather", "arguments": {"city": "Rome"}}])})
    assert row["messages"][1]["tool_calls"][0]["function"]["name"] == "weather"
    assert pd.row_selected({"min_id": 33659}, row) and not pd.row_selected({"min_id": 50000}, row)
    e = {"literal_fields": ["prompt"], "rename": {"inputs": "prompt"}}
    assert pd.prepare_row(e, {"inputs": "[{'content': 'x'}]"})["prompt"] == [{"content": "x"}]
    assert pd.row_selected({"where_ci": {"source": ["codeforces"]}}, {"source": "CodeForces"})
    assert not pd.row_selected({"where_prefix": {"key": ["ai2-adapt-dev/tulu_v3.9_aya"]}},
                               {"key": "personahub_123"})


def test_dedup_key_prompt_side():
    a = {"prompt": "What is  2+2?", "verifier": {"type": "math", "answer": "4"}}
    b = {"prompt": "what is 2+2?", "verifier": {"type": "math", "answer": "4"}}
    assert pd.dedup_key(a) == pd.dedup_key(b)


def test_identity_templates_render():
    rows = ident.build()
    assert len(rows) > 200 and all(r["meta"]["needs_teacher_rewrite"] for r in rows)
    assert {r["language"] for r in rows} >= {"en", "de", "fr", "es", "it", "nl", "pl", "pt"}
    out = list(ident.render(json.loads(json.dumps(rows)), "Testo", "OpenEuroLLM", "June 2026"))
    text = json.dumps(out, ensure_ascii=False)
    assert "{{" not in text and "Testo" in text and "OpenEuroLLM" in text
    # operator persona rows answer with the operator's name
    persona = [r for r in out if r["meta"]["kind"] == "operator_persona"]
    assert persona and all(r["messages"][0]["role"] == "system" for r in persona)
