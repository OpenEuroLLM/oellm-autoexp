"""Official-id constraints in rl/rewards/instruction.py (ground-truth parsing + reward)."""

import json

import pytest

pytest.importorskip("nltk")
pytest.importorskip("langdetect")

from oellm_autoexp.rl.rewards import compute_reward, if_reward  # noqa: E402
from oellm_autoexp.rl.rewards.instruction import (  # noqa: E402
    CHECKERS, constraints_from_ground_truth, needs_prompt)
from oellm_autoexp.rl.rewards import ifeval_official  # noqa: E402

# a real allenai/IF_multi_constraints_upto5 row (key ai2-adapt-dev/tulu_v3.9_aya_100k_79773)
IF_MULTI_GT = ("[{'instruction_id': ['detectable_format:sentence_hyphens', 'last_word:last_word_answer'], "
               "'kwargs': [None, {'last_word': 'brief'}]}]")
RLVR_GT = json.dumps({"func_name": "validate_lowercase", "N": None, "quantifier": None, "end_phrase": None})


def test_registries_sizes():
    # 25 IFEval + 29 IFTrain ids; 58 IFBench OOD ids; 25 RLVR functions
    assert len(ifeval_official.registry("ifevalg")) == 54
    assert len(ifeval_official.registry("ifbench")) == 58
    assert len(ifeval_official.registry("rlvr")) == 25
    assert ifeval_official.suite_of("count:word_count_range") == "ifbench"
    assert ifeval_official.suite_of("copy:repeat_phrase") == "ifevalg"
    assert ifeval_official.suite_of("validate_lowercase") == "rlvr"
    assert ifeval_official.suite_of("nope:nope") is None


def test_if_multi_ground_truth():
    cons = constraints_from_ground_truth(IF_MULTI_GT)
    assert [c["id"] for c in cons] == ["detectable_format:sentence_hyphens", "last_word:last_word_answer"]
    assert cons[1]["kwargs"] == {"last_word": "brief"} and cons[0]["kwargs"] == {}
    good = "Kpanlogo is a drum-Shamisen is a string instrument, brief"
    # last word check strips punctuation and lowercases
    assert if_reward("The answer is brief.", [cons[1]]) == 1.0
    assert if_reward("The answer is long.", [cons[1]]) == 0.0
    assert if_reward(good, cons, mode="mean") >= 0.5


def test_sentence_hyphens_official_semantics():
    spec = constraints_from_ground_truth({"instruction_id": ["detectable_format:sentence_hyphens"], "kwargs": [None]})
    assert if_reward("First sentence.-Second sentence.-Third one.", spec) == 1.0
    assert if_reward("First sentence. Second sentence.", spec) == 0.0


def test_dolci_double_wrapped_bundle():
    inner = "[{'instruction_id': ['keywords:palindrome'], 'kwargs': [None]}]"
    cons = constraints_from_ground_truth(json.dumps([inner]))
    assert cons == [{"type": "official", "suite": "ifevalg", "id": "keywords:palindrome", "kwargs": {}}]
    assert if_reward("the racecar went by.", cons) == 1.0
    assert if_reward("the car went by.", cons) == 0.0
    # official semantics: any whitespace token equal to its reverse, so a one-letter word counts
    assert if_reward("A car went by.", cons) == 1.0


def test_rlvr_func_name():
    cons = constraints_from_ground_truth(RLVR_GT)
    assert cons == [{"type": "official", "suite": "rlvr", "id": "validate_lowercase", "kwargs": {}}]
    assert if_reward("all lowercase here.", cons) == 1.0
    assert if_reward("Not lowercase.", cons) == 0.0


def test_ifbench_word_count_range():
    spec = [{"type": "official", "id": "count:word_count_range", "kwargs": {"min_words": 3, "max_words": 5}}]
    assert if_reward("one two three four", spec) == 1.0
    assert if_reward("one two", spec) == 0.0
    assert if_reward("one two three four five six", spec) == 0.0


def test_nemotron_singleton_keyword_lists_unwrapped():
    gt = {"instruction_id": ["count:count_increment_word"], "kwargs": [{"keyword1": ["help"], "keyword2": ["dump"]}]}
    cons = constraints_from_ground_truth(gt)
    assert cons[0]["kwargs"] == {"keyword1": "help", "keyword2": "dump"}
    # keyword1 once, keyword2 twice
    assert if_reward("I help you. Dump it, dump it now.", cons) == 1.0
    assert if_reward("I help you.", cons) == 0.0


def test_empty_response_fails_and_unknown_raises():
    spec = [{"type": "official", "id": "keywords:palindrome"}]
    assert if_reward("   ", spec) == 0.0
    with pytest.raises(ValueError):
        constraints_from_ground_truth({"instruction_id": ["nope:nope"], "kwargs": [None]})


def test_needs_prompt_false_for_kwarg_based_repeat():
    assert needs_prompt("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}) is False
    assert "official" in CHECKERS


def test_compute_reward_dispatch():
    import asyncio
    spec = {"type": "ifeval", "constraints": constraints_from_ground_truth(RLVR_GT)}
    r, _ = asyncio.run(compute_reward(spec, visible="fine and lowercase"))
    assert r == 1.0
    r, info = asyncio.run(compute_reward(spec, visible="Upper"))
    assert r == 0.0 and info["feedback"]


def test_traces_adapter_official_option():
    from oellm_autoexp.traces import sources

    row = {"prompt": "x", "instruction_id_list": ["language:response_language", "first_word:first_word_answer"],
           "kwargs": [{"language": "de"}, {"first_word": "hallo"}]}
    out = sources.adapt_ifeval(row, {}, {"official": True})
    cons = out["verifier"]["constraints"]
    assert [c["id"] for c in cons] == ["language:response_language", "first_word:first_word_answer"]
    assert if_reward("Hallo wie geht es dir heute? Mir geht es gut, danke der Nachfrage.", cons) == 1.0
    # official semantics: the first whitespace token must equal the word, punctuation included
    assert if_reward("Hallo, wie geht es dir heute? Mir geht es gut, danke der Nachfrage.", cons) == 0.0
    out = sources.adapt_ifeval({"prompt": "y", "ground_truth": RLVR_GT}, {}, {"official": True})
    assert out["verifier"]["constraints"][0]["suite"] == "rlvr"
