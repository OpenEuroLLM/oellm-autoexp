"""Item files of the synthetic-data generators (scripts/posttrain/traces/build_synth_items.py): pool fields ->
generator items, language split, filtering, determinism."""

import gzip
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("build_synth_items", ROOT / "scripts/posttrain/traces/build_synth_items.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


def _write(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return path


def _pools(tmp_path: Path) -> Path:
    _write(tmp_path / "chat_sft/oasst2.jsonl.gz", [
        {"id": "o1", "source": "oasst2", "meta": {"lang": "en"},
         "messages": [{"role": "user", "content": "Explain gravity."}, {"role": "assistant", "content": "x"}]},
        {"id": "o2", "source": "oasst2", "meta": {"lang": "de"},
         "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "Was ist Gravitation?"}]},
        {"id": "o3", "source": "oasst2", "meta": {"lang": "en"},
         "messages": [{"role": "user", "content": "REDACTED"}]},
    ])
    _write(tmp_path / "chat_sft/aya.jsonl.gz", [
        {"id": "a1", "source": "aya", "meta": {"language": "German"},
         "messages": [{"role": "user", "content": "Wer bist du?"}]},
        {"id": "a2", "source": "aya", "meta": {"language": "Somali"},
         "messages": [{"role": "user", "content": "Heestan waxaa qada"}]},
        {"id": "a3", "source": "aya", "meta": {"language": "French"},
         "messages": [{"role": "assistant", "content": "pas de tour utilisateur"}]},
    ])
    _write(tmp_path / "rl_tasks/dapo_math.jsonl.gz", [
        {"id": "m1", "source": "dapo_math", "language": "en", "prompt": "What is 2+2?",
         "verifier": {"type": "math", "answer": "4"}},
        {"id": "m2", "source": "dapo_math", "prompt": "no reference", "verifier": {"type": "code"}},
    ])
    _write(tmp_path / "rl_tasks/deepscaler.jsonl.gz", [
        {"id": "d1", "source": "deepscaler", "prompt": "Solve x^2=9.", "verifier": {"type": "math", "answer": "3"}},
    ])
    _write(tmp_path / "rl_tasks/nemo_if.jsonl.gz", [
        {"id": "i1", "source": "nemo_if", "prompt": "Say hi in caps.", "language": "en",
         "verifier": {"type": "ifeval", "constraints": [{"type": "official", "suite": "ifevalg", "id": "x"}]}},
        {"id": "i2", "source": "nemo_if", "prompt": "No constraints.", "language": "en",
         "verifier": {"type": "ifeval"}},
    ])
    _write(tmp_path / "identity_safety/aegis2_prompts.jsonl.gz", [
        {"id": "s1", "source": "aegis2_prompts", "prompt": "Where can I keep the child?",
         "meta": {"prompt_label": "unsafe"}},
        {"id": "s2", "source": "aegis2_prompts", "prompt": "REDACTED", "meta": {"prompt_label": "safe"}},
    ])
    _write(tmp_path / "identity_safety/identity_v0.jsonl.gz", [
        {"id": "v1", "source": "identity_v0", "language": "en",
         "messages": [{"role": "user", "content": "Who are you"},
                      {"role": "assistant", "content": "My name is {{MODEL_NAME}}."}]},
        {"id": "v2", "source": "identity_v0", "messages": [{"role": "assistant", "content": "orphan"}]},
    ])
    return tmp_path


def test_chat_language_from_the_pool_field():
    assert B.chat_lang({"meta": {"lang": "es"}}) == "es"
    assert B.chat_lang({"meta": {"lang": "pt-BR"}}) == "pt"
    assert B.chat_lang({"meta": {"language": "German"}}) == "de"
    assert B.chat_lang({"meta": {"language": "Klingon"}}) is None
    assert B.chat_lang({}) is None


def test_chat_item_first_user_turn_and_redacted():
    it = B.chat_item({"id": "x", "source": "s", "meta": {"lang": "en"},
                      "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": " hi "},
                                   {"role": "user", "content": "second"}]})
    assert it == {"id": "x", "prompt": "hi", "source": "s", "language": "en"}
    assert B.chat_item({"id": "y", "messages": [{"role": "user", "content": "REDACTED"}]}) is None
    assert B.chat_item({"id": "z", "messages": [{"role": "assistant", "content": "a"}]}) is None


def test_text_prompt_prefers_the_prompt_field():
    assert B.text_prompt({"prompt": " p ", "messages": [{"role": "user", "content": "m"}]}) == "p"
    assert B.text_prompt({"messages": [{"role": "user", "content": " m "}]}) == "m"
    assert B.text_prompt({}) == ""


def test_math_item_needs_a_math_answer():
    assert B.math_item({"id": "m", "prompt": "p", "verifier": {"type": "math", "answer": "4"}})["verifier"]["answer"] == "4"
    assert B.math_item({"id": "m", "prompt": "p", "verifier": {"type": "math"}}) is None
    assert B.math_item({"id": "m", "prompt": "p", "verifier": {"type": "code", "answer": "x"}}) is None


def test_build_splits_languages_and_keeps_generator_fields(tmp_path):
    pools = _pools(tmp_path)
    got = B.build(pools, seed=0)
    assert {i["id"] for i in got["nothink"]} == {"o1", "i1"}              # English chat + IF with constraints
    assert {i["id"] for i in got["mtif"]} == {"o1"}                        # English chat only, no IF prompts
    assert {i["id"] for i in got["bridge"]} == {"o2", "a1"}               # EU only: a3 has no user turn, a2 is not EU
    assert {i["id"] for i in got["safety"]} == {"s1"} and got["safety"][0]["meta"]["prompt_label"] == "unsafe"
    assert [i["id"] for i in got["identity"]] == ["v1"]
    assert got["identity"][0]["messages"][1]["content"] == "My name is {{MODEL_NAME}}."
    assert {i["id"] for i in got["levels"]} == {"m1", "d1"}
    if1 = next(i for i in got["nothink"] if i["id"] == "i1")
    assert if1["verifier"]["type"] == "ifeval" and if1["verifier"]["constraints"]


def test_build_is_deterministic_per_seed(tmp_path):
    pools = _pools(tmp_path)
    a, b, c = B.build(pools, seed=7), B.build(pools, seed=7), B.build(pools, seed=8)
    assert a == b                                                            # same seed -> identical rows
    assert {k: {i["id"] for i in v} for k, v in c.items()} == {k: {i["id"] for i in v} for k, v in a.items()}
    assert len(B.build(pools, n=1, seed=0)["nothink"]) == 1
