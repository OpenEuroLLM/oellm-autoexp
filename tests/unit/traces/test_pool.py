"""Pool schema, source adapters, decontamination, dedup, clustering."""

import json

import numpy as np
import pytest

from oellm_autoexp.traces import cluster, decontam, dedup, sources
from oellm_autoexp.traces.schema import PoolItem, load_pool, normalize_text, text_key, write_pool


def _write(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(p)


def test_pool_item_roundtrip(tmp_path):
    it = PoolItem.from_dict({"id": "s:1", "source": "s", "domain": "math", "prompt": "What is 1+1?",
                             "verifier": {"type": "math", "answer": "2"}, "extra_field": 3})
    assert it.meta["extra_field"] == 3
    write_pool(tmp_path / "p.jsonl", [it])
    (back,) = load_pool(tmp_path / "p.jsonl")
    assert back.prompt == it.prompt and back.verifier == it.verifier
    with pytest.raises(ValueError):
        PoolItem(id="x", source="s", domain="math")
    assert text_key("Hello,  World!") == text_key("hello world")
    assert normalize_text("A\tB") == "a b"


def test_math_adapter_and_build(tmp_path):
    rows = [
        {"problem": "Compute 2+3.", "answer": "5", "question_type": "math-word-problem"},
        {"problem": "Prove that there are infinitely many primes.", "answer": "proof",
         "question_type": "proof"},
        {"problem": "Find x if 2x=6.", "solution": "So $x=\\boxed{3}$.", "question_type": "math-word-problem"},
        {"problem": "No answer here", "question_type": "math-word-problem"},
    ]
    src = {"name": "num", "path": _write(tmp_path, "m.jsonl", rows), "adapter": "math", "licence": "apache-2.0",
           "where": {"question_type": "math-word-problem"}}
    items, st = sources.build_source(src)
    assert [it.verifier["answer"] for it in items] == ["5", "3"]
    assert st["skipped"] == {"filtered": 1, "no answer": 1}
    assert items[0].prompt.endswith("\\boxed{}.") and items[0].licence == "apache-2.0"
    assert items[0].id == "num:000000000"


def test_code_adapters():
    io = sources.adapt_code({"question": "Sum two ints.", "input_output": json.dumps(
        {"inputs": ["1 2\n", "3 4\n"], "outputs": ["3\n", "7\n"]})}, {}, {})
    assert io["verifier"]["mode"] == "io" and len(io["verifier"]["cases"]) == 2
    fn = sources.adapt_code({"question": "Write add.", "input_output": json.dumps(
        {"inputs": [[1, 2]], "outputs": [3], "fn_name": "add"})}, {}, {})
    assert fn["verifier"]["mode"] == "assert" and "assert add(*[1, 2]) == 3" in fn["verifier"]["tests"]
    py = sources.adapt_code({"question": "Write f.", "test": "from solution import f\n\ndef test_f():\n    assert f() == 1\n"},
                            {}, {})
    assert py["verifier"]["mode"] == "functions" and "from solution" not in py["verifier"]["tests"]
    nested = sources.adapt_code({"responses_create_params": {"input": [{"role": "user", "content": "P"}]},
                                 "verifier_metadata": {"unit_tests": {"inputs": ["1\n"], "outputs": ["1\n"]}}},
                                {"prompt": "responses_create_params.input.0.content",
                                 "tests": "verifier_metadata.unit_tests"}, {})
    assert nested["prompt"].startswith("P") and nested["verifier"]["cases"] == [{"input": "1\n", "output": "1\n"}]
    with pytest.raises(sources.Skip):
        sources.adapt_code({"question": "x"}, {}, {})


def test_ifeval_mapping_and_checkers():
    from oellm_autoexp.rl.rewards.instruction import if_reward

    row = {"prompt": "Write about cats.",
           "instruction_id_list": ["length_constraints:number_words", "change_case:english_lowercase",
                                   "detectable_format:number_bullet_lists"],
           "kwargs": [{"num_words": 10, "relation": "less than"}, {}, {"num_bullets": 2}]}
    out = sources.adapt_ifeval(row, {}, {})
    cons = out["verifier"]["constraints"]
    assert cons[0] == {"type": "num_words", "max": 9}
    assert if_reward("* cats purr\n* cats nap", cons) == 1.0
    assert if_reward("* Cats purr\n* cats nap", cons) == 0.0
    # IF_multi_constraints: python-literal ground truth
    gt = "[{'instruction_id': ['punctuation:no_comma'], 'kwargs': [None]}]"
    out = sources.adapt_ifeval({"messages": [{"role": "user", "content": "Hi"}], "ground_truth": gt}, {}, {})
    assert out["verifier"]["constraints"] == [{"type": "no_commas"}]
    with pytest.raises(sources.Skip, match="unmapped"):
        sources.adapt_ifeval({"prompt": "x", "instruction_id_list": ["language:response_language"],
                              "kwargs": [{"language": "de"}]}, {}, {})


def test_mcq_and_rl_task():
    m = sources.adapt_mcq({"question": "Which?", "options": ["red", "blue"], "answer": 1}, {}, {})
    assert m["verifier"] == {"type": "answer", "exact": ["B"]} and "B. blue" in m["prompt"]
    t = sources.adapt_rl_task({"id": "fs1", "prompt": "make a.txt", "tools": ["fs"],
                               "verifier": {"type": "fs_state", "files": {"a.txt": "x"}}}, {}, {})
    assert t["task"]["tools"] == ["fs"] and t["domain"] == "tool"
    it = PoolItem(id="env:fs1", source="env", domain="tool", task=t["task"], verifier=t["verifier"])
    assert it.user_text() == "make a.txt"


# ---------------------------------------------------------------- decontamination

EVAL = ("Let $a$ and $b$ be positive real numbers such that the sum of their squares equals twenty five "
        "and their product equals twelve. Find the value of the sum of a and b.")


def test_decontam_ngram_and_positive_control(tmp_path):
    refs = tmp_path / "refs.jsonl"
    decontam.write_refs_jsonl(refs, [("aime_x", EVAL), ("short", "What is the capital city of France as of today")])
    idx = decontam.NgramIndex.from_refs([str(refs)], n=13)
    assert len(idx) > 0
    assert decontam.positive_control(idx, [EVAL]) == 1.0
    items = [PoolItem(id="a", source="s", domain="math", prompt="Problem: " + EVAL.upper(),
                      verifier={"type": "math", "answer": "7"}),
             PoolItem(id="b", source="s", domain="math", prompt="Compute the area of a circle of radius two.",
                      verifier={"type": "math", "answer": "4\\pi"}),
             PoolItem(id="c", source="s", domain="chat", prompt="What is the capital city of France, as of today?")]
    kept, dropped, st = decontam.decontaminate(items, idx, min_run=25)
    assert [it.id for it in dropped] == ["a", "c"] and [it.id for it in kept] == ["b"]
    assert dropped[0].meta["decontam"]["ref"] == "aime_x" and st["by_ref"]["aime_x"] == 1
    assert kept[0].meta["decontam"]["hit"] is False


def test_decontam_scan_export_roundtrip(tmp_path, tokenizer_path):
    items = [PoolItem(id=f"s:{i}", source="s", domain="math", prompt=f"Problem {i}: compute {i}+1.",
                      verifier={"type": "math", "answer": str(i + 1)}) for i in range(3)]
    st = decontam.export_for_scan(items, tmp_path / "exp", tokenizer_path)
    assert st["docs"] == 3 and (tmp_path / "exp" / "pool" / "pool_text_document.idx").exists()
    out = tmp_path / "out" / "pool"
    out.mkdir(parents=True)
    np.savez(out / "pool_text_document.removed.npz", doc=np.array([1]))
    kept, dropped = decontam.apply_scan_drops(items, tmp_path / "exp", tmp_path / "out")
    assert [it.id for it in dropped] == ["s:1"] and len(kept) == 2


# ---------------------------------------------------------------- dedup / cluster

def test_dedup_exact_and_near():
    base = "A train leaves the station at 3 pm traveling at sixty miles per hour toward a city two hundred miles away."
    items = [PoolItem(id="1", source="a", domain="math", prompt=base, verifier={"type": "math", "answer": "1"}),
             PoolItem(id="2", source="b", domain="math", prompt=base.upper() + "!!"),  # exact after normalization
             PoolItem(id="3", source="b", domain="math", prompt=base.replace("toward", "towards")),  # near
             PoolItem(id="4", source="c", domain="math", prompt="Completely different question about prime numbers.")]
    kept, st = dedup.dedup(items, threshold=0.7)
    assert st["exact_dups"] == 1 and st["near_dups"] == 1
    assert sorted(it.id for it in kept) == ["1", "4"]  # the first of a group is kept (no priority given)


def test_kmeans_cap_balance():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 16))
    x = np.concatenate([c + 0.05 * rng.normal(size=(n, 16)) for c, n in zip(centers, (50, 10, 5))])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    _c, lab = cluster.kmeans(x, 3, seed=0, device="cpu")
    sizes = sorted(np.bincount(lab).tolist())
    assert sizes == [5, 10, 50]
    items = [PoolItem(id=str(i), source="s", domain="math", prompt=f"p{i}") for i in range(len(x))]
    items[-1].meta["difficulty"] = {"label": "hard"}
    cluster.assign_clusters(items, x, 3, seed=0, device="cpu")
    kept, st = cluster.cap_clusters(items, cap=8)
    assert len(kept) == 8 + 8 + 5 and st["removed_by_cap"] == 42 + 2
    assert items[-1] in kept  # hard items first within a capped cluster (cluster of 5: all kept anyway)
    mixed = [PoolItem(id=f"m{i}", source="s", domain="math", prompt="x") for i in range(100)] + \
            [PoolItem(id=f"c{i}", source="s", domain="code", prompt="x") for i in range(10)]
    out, sb = cluster.balance(mixed, {"math": 0.5, "code": 0.5}, total=40)
    got = {d: sum(it.domain == d for it in out) for d in ("math", "code")}
    assert got == {"math": 30, "code": 10}  # code has only 10: its remainder goes to math


def test_hash_embed_similarity():
    from oellm_autoexp.traces.embed import hash_embed

    e = hash_embed(["solve the quadratic equation x^2 - 5x + 6 = 0", "solve the quadratic equation x^2 - 7x + 12 = 0",
                    "write a python function that reverses a linked list"], dim=512)
    assert e[0] @ e[1] > e[0] @ e[2]
