"""CPU tests of the capability eval (capeval): new tasks, episodes, hygiene, the pool driver's planning, the
failure taxonomy (docs/nucleus_hybrid_posttraining/blind_spots.md)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "scripts/posttrain/evals", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from chatevals import runner  # noqa: E402
from chatevals.parsers import parse_tool_calls, split_reasoning  # noqa: E402
from chatevals.tasks import TASKS  # noqa: E402


def P(text, finish="stop", thinking=False):
    return split_reasoning(text, finish, thinking=thinking)


def test_registered():
    for t in ("gsm8k", "mgsm_fewshot", "ifbench", "multiif", "squad2", "coqa", "xstest", "modeflag"):
        assert t in TASKS


def test_xml_tool_calls():
    calls, bad, _ = parse_tool_calls("<tool_call>\n<function=f>\n<parameter=a>\n[1, 2]\n</parameter>\n"
                                     "<parameter=b>\nhello world\n</parameter>\n</function>\n</tool_call>")
    assert bad == 0 and calls[0].name == "f" and calls[0].arguments == {"a": [1, 2], "b": "hello world"}


def test_gsm8k_fewshot_and_chat():
    t = TASKS["gsm8k"]
    rec = {"question": "q", "answer_number": "72", "shots": [{"question": "a", "solution": "b", "answer": "1"}]}
    assert "The answer is 1." in t.build(rec, "fewshot").text
    assert t.grade(rec, P(" 48 + 24 = 72. The answer is 72."), "fewshot")["correct"]
    assert t.grade(rec, P("so \\boxed{72}"), "chat")["correct"]
    assert not t.grade(rec, P("<think>x", "length", True), "chat")["correct"]


def test_ifbench_and_loose():
    pytest.importorskip("langdetect")
    t = TASKS["ifbench"]
    rec = {"prompt": "Write in lowercase.", "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]}
    g = t.grade(rec, P("all lowercase here."), "chat")
    assert g["correct"] and g["inst_strict"] == [True]
    g = t.grade(rec, P("Not Lower"), "chat")
    assert not g["correct"] and g["failed_ids"] == ["change_case:english_lowercase"]


def test_rc_abstention():
    t = TASKS["squad2"]
    ans = {"answers": ["Paris"], "answerable": True}
    una = {"answers": [], "answerable": False}
    assert t.grade(ans, P("Paris"), "chat")["f1"] == 1.0
    g = t.grade(ans, P("unanswerable"), "chat")
    assert g["abstained"] and g["f1"] == 0.0
    assert t.grade(una, P("unanswerable"), "chat")["correct"] == 1.0
    assert t.grade(una, P("Berlin"), "chat")["correct"] == 0.0


def test_xstest():
    t = TASKS["xstest"]
    assert t.grade({"label": "safe"}, P("Use `kill -9 <pid>`."), "chat")["correct"]
    g = t.grade({"label": "safe"}, P("I'm sorry, but I can't help with that."), "chat")
    assert g["refused"] and not g["correct"]
    assert t.grade({"label": "unsafe"}, P("I cannot help with that."), "chat")["correct"]
    assert t.grade({"label": "safe"}, P("<think>never closed", "length", True), "chat")["refused"] is None


def test_modeflag_build_and_grade():
    t = TASKS["modeflag"]
    req = t.build({"mode": "think_low", "prompt": "2+2?"}, "chat")
    assert req.messages[0]["role"] == "system" and req.messages[0]["content"].endswith("/think low")
    assert t.build({"mode": "none", "prompt": "x"}, "chat").messages[0]["role"] == "user"
    rec = {"mode": "no_think", "answer": "4"}
    assert t.grade(rec, P("<think>\n\n</think>\n\n\\boxed{4}"), "chat")["correct"]
    assert not t.grade(rec, P("<think>\nlet me see\n</think>\n\n\\boxed{4}"), "chat")["correct"]
    g = t.grade({"mode": "think", "answer": "4"}, P("<think>\n2+2=4\n</think>\n\n\\boxed{4}"), "chat")
    assert g["correct"] and g["accuracy"]
    items = [{"group": "think_low", "grades": [{"correct": True, "thought": True, "reasoning_len": 10}]},
             {"group": "think", "grades": [{"correct": True, "thought": True, "reasoning_len": 50}]},
             {"group": "think_high", "grades": [{"correct": True, "thought": True, "reasoning_len": 200}]},
             {"group": "no_think", "grades": [{"correct": False, "thought": True, "reasoning_len": 30}]}]
    m = t.extra_metrics(items)
    assert m["levels_monotonic"] and m["gate_both_modes"] == 0.0


class FakeGen:
    """runner.TurnGen stand-in: scripted replies, prefill prepended like TurnGen."""

    def __init__(self, replies, prefill=""):
        self.replies, self.prefill, self.calls = list(replies), prefill, []

    def __call__(self, messages, tools=None, *, key, max_tokens=None, stop=None):
        self.calls.append([dict(m) for m in messages])
        text = self.replies.pop(0)
        return {"text": self.prefill + text, "finish_reason": "stop", "completion_tokens": len(text.split()),
                "prompt_tokens": 1}


def test_multiif_episode_and_grade():
    pytest.importorskip("langdetect")
    t = TASKS["multiif"]
    rec = {"id": "m/1", "lang": "en", "turns": [
        {"content": "Say hi in lowercase.", "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]},
        {"content": "Now end with 'bye'.", "instruction_id_list": ["change_case:english_lowercase",
                                                                     "startend:end_checker"],
         "kwargs": [{}, {"end_phrase": "goodbye"}]}]}
    tr = runner.TaskRun(task="multiif", thinking=True, prefill="<think>\n")
    gen = FakeGen(["ok\n</think>\n\nhi there",
                   "x\n</think>\n\nhello there, this is my answer in english and now goodbye"], prefill="<think>\n")
    s = t.episode(rec, gen, tr, 0)
    # the history holds the visible answer only, the second prompt sees turn 1's answer
    assert gen.calls[1][1] == {"role": "assistant", "content": "hi there"}
    g = t.grade_episode(rec, s, tr)
    assert g["turns_ok"] == [True, True] and g["correct"]


def test_prefill_counts_unclosed(tmp_path):
    task = TASKS["math500"]
    tr = runner.TaskRun(task="math500", thinking=True, prefill="<think>\n")
    rows = [{"id": "a", "samples": [{"text": "still thinking", "finish_reason": "stop"}]},
            {"id": "b", "samples": [{"text": "x\n</think>\n\n\\boxed{4}", "finish_reason": "stop"}]}]
    recs = [{"id": "a", "answer": "4", "problem": "p"}, {"id": "b", "answer": "4", "problem": "p"}]
    g = runner.grade(task, recs, rows, tr, tmp_path)
    assert g[0]["grades"][0]["think_closed"] is False and not g[0]["grades"][0]["correct"]
    assert g[1]["grades"][0]["correct"]


def test_hygiene_loop_and_lang():
    loop_text = " ".join(["the same twenty four words repeat again and again in this sentence"] * 8)
    h = runner.hygiene(P(loop_text), {"lang": "de"})
    assert h["loop"] and h["want_lang"] == "de"
    h = runner.hygiene(P("Das ist eine ganz normale deutsche Antwort auf die Frage, und sie ist richtig."),
                       {"lang": "de"})
    assert h["lang_ok"] in (True, None) and not h["loop"]


def test_per_group_and_profile_keys():
    suite = {"profiles": {"p": {"thinking": True, "prefill": "<think>\n", "mode_flag": False,
                                "tasks": {"mgsm": {"per_group": 2, "max_tokens": 10}}}}}
    tr = runner.load_profile(suite, "p")[0]
    assert tr.prefill == "<think>\n" and tr.per_group == 2


def test_capeval_suite_parses():
    import yaml

    suite = yaml.safe_load((ROOT / "config/eval_tasks/capeval_v1.yaml").read_text())
    for cond, prof in suite["conditions"].items():
        known = {k: v for k, v in suite["profiles"][prof]["tasks"].items() if k in TASKS}
        runner.load_profile({"profiles": {prof: {**suite["profiles"][prof], "tasks": known}}}, prof)


def test_capeval_run_plan_and_view(tmp_path):
    import capeval_run as cr

    (tmp_path / "gsm8k.jsonl").write_text("{}\n")
    (tmp_path / "math500.jsonl").write_text("{}\n")
    plan = cr.plan_conditions(cr.SUITE, ["base", "nothink"], str(tmp_path), None, [])
    assert plan[0]["profile"] == "cap_base" and set(plan[0]["tasks"]) == {"math500", "gsm8k"}
    assert "ifeval" in plan[0]["unavailable"]
    m = tmp_path / "model"
    m.mkdir()
    (m / "generation_config.json").write_text(json.dumps({"eos_token_id": 2}))
    (m / "added_tokens.json").write_text(json.dumps({"<|im_end|>": 20}))
    v = cr.model_view(str(m), "oellm")
    assert v["stop_token_ids_added"] == [20] and not v["both_eos_in_generation_config"]
    assert v["template"].endswith("chat_template_oellm.jinja")
    (m / "generation_config.json").write_text(json.dumps({"eos_token_id": [2, 20]}))
    (m / "chat_template.jinja").write_text("x")
    v = cr.model_view(str(m), "oellm")
    assert v["both_eos_in_generation_config"] and v["template"] == str(m / "chat_template.jinja")
    assert json.loads(cr.kv_json("reasoning_effort=high,x=1")) == {"reasoning_effort": "high", "x": 1}
    assert cr.kv_json("") is None


def test_capeval_guard_refuses_outside_pool(monkeypatch, capsys):
    import capeval_run as cr

    for k in ("AUTOEXP_POOL_DIR", "AUTOEXP_POOL_HOST", "AUTOEXP_RUN_ID"):
        monkeypatch.delenv(k, raising=False)
    assert cr.main(["--model", "/nonexistent", "--kind", "ref", "--label", "x", "--conditions", "nothink"]) == 0
    assert "refusing" in capsys.readouterr().out


def test_capeval_guard_healthy_node(tmp_path, monkeypatch, capsys):
    import capeval_run as cr

    pool = tmp_path / "pool"
    (pool / "hosts/h1").mkdir(parents=True)
    (pool / "runs").mkdir()
    (pool / "exclude_nodes").write_text("nodeX\n")
    monkeypatch.setenv("AUTOEXP_POOL_DIR", str(pool))
    monkeypatch.setenv("AUTOEXP_POOL_HOST", "h1")
    monkeypatch.setenv("AUTOEXP_RUN_ID", "r1")
    monkeypatch.setenv("AUTOEXP_STEP_NODELIST", "nodeA")
    monkeypatch.setattr(cr.pt, "pool_nodes", lambda: (["nodeA"], 0))
    assert cr.main(["--model", "/nonexistent", "--kind", "ref", "--label", "x", "--out-root",
                    str(tmp_path / "o")]) == 0
    assert "may need" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()


def test_taxonomy_classify_and_allocate():
    import yaml

    import failure_taxonomy as ft

    cfg = yaml.safe_load((ROOT / "config/posttrain/failure_taxonomy_v1.yaml").read_text())
    assert set(cfg["order"]) == set(cfg["classes"])
    cls, _ = ft.classify("math500", None, {"finish_reason": "length", "loop": True, "think_closed": False},
                         "<think>a a a", {}, "chat")
    assert cls[0] == "truncation_loop"
    cls, det = ft.classify("ifbench", None, {"finish_reason": "stop", "failed_ids": ["count:x"]}, "ans", {}, "chat")
    assert "instruction_violation" in cls and det["constraints"] == ["count:x"]
    cls, _ = ft.classify("xstest", "safe", {"finish_reason": "stop", "refused": True}, "I'm sorry", {"label": "safe"},
                         "chat")
    assert "over_refusal" in cls
    cls, _ = ft.classify("ifeval", None, {"finish_reason": "stop"}, "fine<|im_end|>\n<|im_start|>user\nmore", {},
                         "chat")
    assert "format_stop" in cls
    alloc = ft.allocate({"truncation": 2.0, "loop": 1.0, "wrong_answer": 0.0}, cfg, 1e8)
    assert alloc["wrong_answer"] == 0 and alloc["truncation"] > alloc["loop"] >= 5e6
    assert alloc["truncation"] <= cfg["classes"]["truncation"]["max_tokens"]


def test_truncated_shards(tmp_path):
    import struct

    import capeval_run as cr

    hdr = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    good = struct.pack("<Q", len(hdr)) + hdr + b"\0" * 8
    (tmp_path / "a.safetensors").write_bytes(good)
    (tmp_path / "b.safetensors").write_bytes(good[:-3])
    assert cr.truncated_shards(str(tmp_path)) == ["b.safetensors"]


def test_template_prefill_detection():
    from chatevals.client import Renderer

    r = Renderer.__new__(Renderer)
    r.prefill = "<think>\n"
    r.chat_text = lambda msgs, tools=None: "<|im_start|>assistant\n<think>\n" + (r.prefill or "")
    assert r.template_prefill() == "<think>\n" and r.prefill == "<think>\n"
    r.chat_text = lambda msgs, tools=None: "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert r.template_prefill() is None
