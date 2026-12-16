"""BFCL multi-turn in our tool format (scripts/posttrain/evals/chatevals/bfcl_mt.py): a scripted model replaying the
ground-truth calls as <tool_call> JSON scores correct, a wrong call does not; real BFCL records when the bfcl_eval
data is available ($OELLM_BFCL_DATA or an importable bfcl_eval)."""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/posttrain/evals"))
sys.path.insert(0, str(ROOT))

pytest.importorskip("mpmath")
from chatevals import bfcl_mt  # noqa: E402
from chatevals.vendor_bfcl import multi_turn_utils as MU  # noqa: E402

TR = SimpleNamespace(thinking=False, max_turns=None)


def _kwargs(rec: dict, call: str) -> tuple[str, dict]:
    """GT call string -> (name, kwargs) with positional args named from the API method signature."""
    name, args, kwargs = MU.parse_call(call)
    for cls in rec["involved_classes"]:
        inst = MU.new_instance(cls, rec["initial_config"], bool(rec.get("long_context")))
        m = getattr(inst, name, None)
        if m is not None:
            params = [p for p in inspect.signature(m).parameters]
            kwargs = {**dict(zip(params, args)), **kwargs}
            break
    return name, kwargs


def replay_gen(rec: dict, wrong: bool = False):
    def gen(messages, tools=None, *, key, max_tokens=None, stop=None):
        t, step = (int(x) for x in key.split("/")[-2:])
        calls = rec["ground_truth"][t]
        if step > 0 or not calls:
            return {"text": "Done.", "finish_reason": "stop", "completion_tokens": 2, "prompt_tokens": 10}
        blocks = []
        for c in calls:
            name, kw = _kwargs(rec, c)
            if wrong:
                kw = {k: (v + "_x" if isinstance(v, str) else v) for k, v in kw.items()}
            blocks.append("<tool_call>\n" + json.dumps({"name": name, "arguments": kw}) + "\n</tool_call>")
        return {"text": "<think>\nplan\n</think>\n\n" + "\n".join(blocks), "finish_reason": "stop",
                "completion_tokens": 20, "prompt_tokens": 10}
    return gen


def _fs(contents: dict) -> dict:
    return {"GorillaFileSystem": {"root": {"alex": {"type": "directory", "contents": contents}}}}


def synthetic() -> list[dict]:
    docs = [{"name": n, "description": n, "parameters": {"type": "dict", "properties": {}, "required": []}}
            for n in ("ls", "mkdir", "cd", "touch", "add")]
    cfg = _fs({"docs": {"type": "directory", "contents": {}}})
    common = {"initial_config": cfg, "involved_classes": ["GorillaFileSystem", "MathAPI"]}
    q = [[{"role": "user", "content": "Go to docs and create the directory 'reports'."}],
         [{"role": "user", "content": "Now create the file notes.txt there."}],
         [{"role": "user", "content": "What is 2 + 3?"}]]
    gt = [["cd(folder='docs')", "mkdir(dir_name='reports')"], ["cd(folder='reports')", "touch(file_name='notes.txt')"],
          ["add(a=2, b=3)"]]
    base = {"id": "bfcl_mt/multi_turn_base_9001", "bfcl_id": "multi_turn_base_9001", "category": "base",
            "question": q, "ground_truth": gt, "functions": docs, "missed_function": {}, **common}
    # miss_func: 'touch' is held out until turn 2 (turn 1's ground truth is empty)
    mf = {**base, "id": "bfcl_mt/multi_turn_miss_func_9001", "bfcl_id": "multi_turn_miss_func_9001",
          "category": "miss_func", "question": [q[0], q[1], [], q[2]], "ground_truth": [gt[0], [], gt[1], gt[2]],
          "functions": [d for d in docs if d["name"] != "touch"],
          "missed_function": {"2": [d for d in docs if d["name"] == "touch"]}}
    lc = {**base, "id": "bfcl_mt/multi_turn_long_context_9001", "bfcl_id": "multi_turn_long_context_9001",
          "category": "long_context", "long_context": True}
    return [base, mf, lc]


@pytest.mark.parametrize("rec", synthetic(), ids=lambda r: r["category"])
def test_replay_correct_wrong_fails(rec):
    task = bfcl_mt.BFCLMultiTurnTask()
    ok = task.episode(rec, replay_gen(rec), TR, 0)
    assert len(ok["turns"]) == len(rec["ground_truth"]) and not ok["force_terminated"]
    g = task.grade_episode(rec, ok, TR)
    assert g["correct"], g
    bad = task.episode(rec, replay_gen(rec, wrong=True), TR, 0)
    assert not task.grade_episode(rec, bad, TR)["correct"]


def test_miss_func_adds_tool_and_message():
    rec = synthetic()[1]
    seen = []

    def gen(messages, tools=None, *, key, **kw):
        seen.append(([t["function"]["name"] for t in tools], messages[-1]["content"]))
        return {"text": "ok", "finish_reason": "stop", "completion_tokens": 1, "prompt_tokens": 1}

    s = bfcl_mt.BFCLMultiTurnTask().episode(rec, gen, TR, 0)
    assert "touch" not in seen[1][0] and "touch" in seen[2][0]
    assert seen[2][1] == bfcl_mt.ADDITIONAL_FUNCTION_PROMPT
    g = bfcl_mt.BFCLMultiTurnTask().grade_episode(rec, s, TR)
    assert not g["correct"] and g["error_type"] == "multi_turn:empty_turn_model_response"


def test_step_limit_force_terminates():
    rec = synthetic()[0]

    def gen(messages, tools=None, *, key, **kw):  # calls ls forever
        return {"text": '<tool_call>\n{"name": "ls", "arguments": {}}\n</tool_call>', "finish_reason": "stop",
                "completion_tokens": 5, "prompt_tokens": 1}

    s = bfcl_mt.BFCLMultiTurnTask().episode(rec, gen, SimpleNamespace(thinking=False, max_turns=3), 0)
    assert s["force_terminated"] and len(s["turns"]) == 1
    assert bfcl_mt.BFCLMultiTurnTask().grade_episode(rec, s, TR)["error_type"] == "multi_turn:force_terminated"


def test_unknown_function_counted_and_no_eval():
    rec = synthetic()[0]

    def gen(messages, tools=None, *, key, **kw):
        step = int(key.split("/")[-1])
        text = ('<tool_call>\n{"name": "__import__", "arguments": {"name": "os"}}\n</tool_call>' if step == 0
                else "done")
        return {"text": text, "finish_reason": "stop", "completion_tokens": 1, "prompt_tokens": 1}

    s = bfcl_mt.BFCLMultiTurnTask().episode(rec, gen, TR, 0)
    assert s["unknown_function_calls"] == 3  # one per user turn
    assert not bfcl_mt.BFCLMultiTurnTask().grade_episode(rec, s, TR)["correct"]


def _real_data():
    if os.environ.get("OELLM_BFCL_DATA"):
        return Path(os.environ["OELLM_BFCL_DATA"])
    spec = importlib.util.find_spec("bfcl_eval")
    return Path(list(spec.submodule_search_locations)[0]) / "data" if spec else None


@pytest.mark.skipif(_real_data() is None or not _real_data().exists(), reason="no bfcl_eval data")
def test_real_records_replay():
    recs = bfcl_mt.build_records(_real_data(), per_category=50)
    assert len(recs) == 200
    task = bfcl_mt.BFCLMultiTurnTask()
    for cat in bfcl_mt.CATEGORIES:
        for rec in [r for r in recs if r["category"] == cat][:4]:
            g = task.grade_episode(rec, task.episode(rec, replay_gen(rec), TR, 0), TR)
            assert g["correct"], (rec["id"], g)
        rec = [r for r in recs if r["category"] == cat][0]
        assert not task.grade_episode(rec, task.episode(rec, replay_gen(rec, wrong=True), TR, 0), TR)["correct"]
