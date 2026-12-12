"""Chat-eval harness: parsers, graders, task prompts, runner (fake server), data prep pieces."""

from __future__ import annotations

import base64
import json
import pickle
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EVALS = ROOT / "scripts" / "posttrain" / "evals"
for p in (str(EVALS), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from chatevals import graders as G  # noqa: E402
from chatevals import runner  # noqa: E402
from chatevals.parsers import parse_tool_calls, split_reasoning, strip_special  # noqa: E402
from chatevals.tasks import TASKS, get_task  # noqa: E402

# --------------------------------------------------------------------------- parsers


def test_split_reasoning_open_and_close():
    p = split_reasoning("<think>\nlet me see\n</think>\n\nThe answer is \\boxed{4}.<|im_end|>")
    assert p.reasoning == "let me see" and p.answer == "The answer is \\boxed{4}."
    assert p.think_closed and not p.truncated


def test_split_reasoning_prefilled_think():
    # Qwen3-Thinking / Qwen3.5 templates prefill "<think>\n": only the closing tag is generated
    p = split_reasoning("hmm 2+2\n</think>\n\n4", "stop")
    assert p.reasoning == "hmm 2+2" and p.answer == "4" and p.think_closed


def test_split_reasoning_unclosed_and_truncated():
    p = split_reasoning("<think>\nstill thinking", "length")
    assert not p.think_closed and p.answer == "" and p.truncated
    # thinking requested, truncated, no tags at all (prefilled <think>): unfinished
    assert not split_reasoning("long reasoning \\boxed{3}", "length", thinking=True).scorable
    # no-think mode: a truncated answer is still an answer
    q = split_reasoning("partial \\boxed{3}", "length", thinking=False)
    assert q.scorable and q.answer.endswith("{3}")


def test_split_reasoning_no_think_and_empty_block():
    assert split_reasoning("plain answer", "stop").answer == "plain answer"
    p = split_reasoning("<think>\n\n</think>\n\nok")  # our no-think rendering's empty block
    assert p.answer == "ok" and p.reasoning == ""


def test_split_reasoning_server_parser():
    p = split_reasoning("final", "stop", reasoning_content="r")
    assert p.answer == "final" and p.reasoning == "r"


def test_strip_special():
    assert strip_special("<bos>hi<|im_end|>\n<eos>junk") == "hi"
    assert strip_special("a<eos>") == "a"


def test_parse_tool_calls_variants():
    text = ('Sure.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
            '\n<tool_call>\n{"name": "f", "arguments": "{\\"x\\": 1}"}\n</tool_call>')
    calls, bad, content = parse_tool_calls(text)
    assert [c.name for c in calls] == ["get_weather", "f"] and calls[1].arguments == {"x": 1}
    assert bad == 0 and content == "Sure."
    # python literal, missing closing tag at the end, list in one block, OpenAI wrapper
    calls, bad, _ = parse_tool_calls("<tool_call>{'name': 'g', 'arguments': {'ok': True}}")
    assert calls[0].arguments == {"ok": True} and bad == 0
    calls, _, _ = parse_tool_calls('<tool_call>[{"name": "a", "arguments": {}}, '
                                   '{"function": {"name": "b", "arguments": {"y": 2}}}]</tool_call>')
    assert [c.name for c in calls] == ["a", "b"]
    calls, bad, _ = parse_tool_calls("<tool_call>not json</tool_call>")
    assert calls == [] and bad == 1
    assert parse_tool_calls("no calls here") == ([], 0, "no calls here")


# --------------------------------------------------------------------------- graders


def test_pass_at_k():
    assert G.pass_at_k(16, 0, 1) == 0.0
    assert G.pass_at_k(16, 16, 4) == 1.0
    assert G.pass_at_k(4, 1, 1) == pytest.approx(0.25)
    assert G.pass_at_k(4, 1, 2) == pytest.approx(0.5)
    assert G.pass_at_k(10, 3, 5) == pytest.approx(1 - (7 * 6 * 5 * 4 * 3) / (10 * 9 * 8 * 7 * 6))
    with pytest.raises(ValueError):
        G.pass_at_k(2, 1, 3)


def test_majority():
    assert G.majority_correct(["4", "4", "5"], [True, True, False]) is True
    assert G.majority_correct(["5", "5", "4"], [False, False, True]) is False
    assert G.majority_correct([None, None], [False, False]) is False


@pytest.mark.parametrize("answer,gold,ok", [
    ("so \\boxed{204}", "204", True),
    ("\\boxed{0204}", "204", True),
    ("\\boxed{\\frac{1}{2}}", "0.5", True),
    ("\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "\\left( 3, \\frac{\\pi}{2} \\right)", True),
    ("\\boxed{205}", "204", False),
    ("no final answer", "204", False),
    ("Final Answer: The final answer is $24$. I hope it is correct.", "24", True),
])
def test_grade_math(answer, gold, ok):
    assert G.grade_math(answer, gold)[0] is ok


def test_grade_number():
    assert G.grade_number("Sie nimmt \\boxed{18} Dollar ein.", 18.0)[0]
    assert G.grade_number("... also 1,000 Dollar", 1000)[0]
    assert not G.grade_number("\\boxed{17}", 18)[0]


@pytest.mark.parametrize("text,letter", [
    ("Reasoning...\nAnswer: C", "C"),
    ("Answer: **B**", "B"),
    ("The answer is (D).", "D"),
    ("\\boxed{A}", "A"),
    ("\\boxed{\\text{B}}", "B"),
    ("Answer: A ... wait, Answer: D", "D"),
    ("I am not sure", None),
])
def test_extract_choice(text, letter):
    assert G.extract_choice(text) == letter


def _call(name, **args):
    from chatevals.parsers import ToolCall
    return ToolCall(name, args)


def test_bfcl_simple_optional_and_strings():
    gt = [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]
    assert G.grade_bfcl([_call("calculate_triangle_area", base=10, height=5)], gt, "simple")
    assert G.grade_bfcl([_call("calculate_triangle_area", base=10, height=5, unit="Units")], gt, "simple")
    assert G.grade_bfcl([_call("calculate_triangle_area", base=10.0, height="5")], gt, "simple")
    assert not G.grade_bfcl([_call("calculate_triangle_area", base=10)], gt, "simple")  # required missing
    assert not G.grade_bfcl([_call("calculate_triangle_area", base=10, height=5, color="red")], gt,
                            "simple")  # unknown param
    assert not G.grade_bfcl([_call("other", base=10, height=5)], gt, "simple")
    assert not G.grade_bfcl([_call("calculate_triangle_area", base=10, height=5)] * 2, gt, "simple")
    assert not G.grade_bfcl([_call("calculate_triangle_area", base=10, height=5)], gt, "simple",
                            malformed=1)


def test_bfcl_parallel_order_free_and_irrelevance():
    gt = [{"spotify.play": {"artist": ["Taylor Swift"], "duration": [20]}},
          {"spotify.play": {"artist": ["Maroon 5"], "duration": [15]}}]
    calls = [_call("spotify.play", artist="Maroon 5", duration=15),
             _call("spotify.play", artist="taylor swift", duration=20)]
    assert G.grade_bfcl(calls, gt, "parallel")
    assert not G.grade_bfcl(calls[:1], gt, "parallel")
    assert not G.grade_bfcl([calls[0], calls[0]], gt, "parallel")
    assert G.grade_bfcl([], None, "irrelevance")
    assert not G.grade_bfcl([calls[0]], None, "irrelevance")
    assert not G.grade_bfcl([], None, "irrelevance", malformed=1)


def test_bfcl_nested_values():
    gt = [{"f": {"multiples": [[3, 5]], "opts": [{"a": ["x"], "b": ["", 2]}]}}]
    assert G.grade_bfcl([_call("f", multiples=[3, 5], opts={"a": "X"})], gt, "simple")
    assert not G.grade_bfcl([_call("f", multiples=[5, 3], opts={"a": "x"})], gt, "simple")


def test_bfcl_tool_schema_types():
    fn = {"name": "f", "description": "d", "parameters": {"type": "dict", "properties": {
        "x": {"type": "float"}, "t": {"type": "tuple", "items": {"type": "integer"}}}}}
    s = G.bfcl_tool_schema(fn)
    assert s["type"] == "function" and s["function"]["parameters"]["type"] == "object"
    assert s["function"]["parameters"]["properties"]["x"]["type"] == "number"
    assert s["function"]["parameters"]["properties"]["t"]["type"] == "array"


def test_extract_code():
    t = "x\n```text\nnope\n```\n```python\nprint(1)\n```\n```python\nprint(2)\n```"
    assert G.extract_code(t).strip() == "print(2)"
    assert G.extract_code("```\nprint(3)\n```").strip() == "print(3)"
    assert G.extract_code("```python\nprint(4)\n").strip() == "print(4)"  # unterminated (truncated)
    assert G.extract_code("no code") is None


def test_lcb_output_equal():
    assert G.lcb_output_equal("1 2\n3\n\n", "1 2\n3")
    assert G.lcb_output_equal("0.3333333\n", "0.33333333")
    assert not G.lcb_output_equal("1 2", "1 3")
    assert not G.lcb_output_equal("1\n2", "1")


def _lcb_rec(tests, functional=False, func=None):
    pub, priv = tests[:1], tests[1:]
    blob = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(priv)))).decode()
    return {"id": "lcb/x", "public_test_cases": json.dumps(pub), "private_test_cases": blob,
            "metadata": json.dumps({"func_name": func} if func else {}), "difficulty": "easy",
            "starter_code": "class Solution:\n    def f(self, a: int) -> int:\n" if functional else ""}


def test_decode_lcb_tests():
    rec = _lcb_rec([{"input": "1", "output": "2", "testtype": "stdin"},
                    {"input": "3", "output": "4", "testtype": "stdin"}])
    assert [t["input"] for t in G.decode_lcb_tests(rec)] == ["1", "3"]


@pytest.fixture(scope="module")
def sandbox():
    return G.make_sandbox(require=())


def test_grade_lcb_stdin(sandbox, tmp_path):
    rec = _lcb_rec([{"input": "20 25\n", "output": "2025\n", "testtype": "stdin"},
                    {"input": "30 25\n", "output": "3025\n", "testtype": "stdin"}])
    good = "a, b = map(int, input().split())\nprint((a + b) ** 2)\n"
    bad = "a, b = map(int, input().split())\nprint(a + b)\n"
    assert G.run_coro(G.grade_lcb(good, rec, sandbox, workspace_root=str(tmp_path)))["correct"]
    r = G.run_coro(G.grade_lcb(bad, rec, sandbox, workspace_root=str(tmp_path)))
    assert not r["correct"] and r["failed_test"] == 0
    slow = "import time\ntime.sleep(5)\n"
    r = G.run_coro(G.grade_lcb(slow, rec, sandbox, per_test_s=0.5, workspace_root=str(tmp_path)))
    assert not r["correct"] and r["error"] == "time limit"
    assert G.run_coro(G.grade_lcb(None, rec, sandbox))["error"] == "no code block"


def test_grade_lcb_functional(sandbox, tmp_path):
    rec = _lcb_rec([{"input": "[[1, 2], [3, 4]]", "output": "[1, 4]", "testtype": "functional"},
                    {"input": "[[2, 1], [2, 1], [2, 1]]\n", "output": "[2, 1, 2]",
                     "testtype": "functional"}], functional=True, func="zigzag")
    good = ("class Solution:\n    def zigzag(self, grid: List[List[int]]) -> List[int]:\n"
            "        flat = []\n        for i, row in enumerate(grid):\n"
            "            flat += row if i % 2 == 0 else row[::-1]\n        return flat[::2]\n")
    r = G.run_coro(G.grade_lcb(good, rec, sandbox, workspace_root=str(tmp_path)))
    assert r["correct"], r
    wrong = "class Solution:\n    def zigzag(self, grid):\n        return (1, 4)\n"  # tuple == list after JSON
    r = G.run_coro(G.grade_lcb(wrong, rec, sandbox, workspace_root=str(tmp_path)))
    assert not r["correct"] and r["failed_test"] == 1
    raises = "class Solution:\n    def zigzag(self, grid):\n        raise ValueError('x')\n"
    r = G.run_coro(G.grade_lcb(raises, rec, sandbox, workspace_root=str(tmp_path)))
    assert not r["correct"] and "ValueError" in r["error"]


HE_REC = {
    "id": "HumanEval/x", "entry_point": "add", "prompt_code": "def add(a, b):\n    \"\"\"sum\"\"\"\n",
    "test": ("def check(candidate):\n    inputs = [[1, 2], [3, 4]]\n    results = [3, 7]\n"
             "    for inp, exp in zip(inputs, results):\n        assert candidate(*inp) == exp\n"),
    "check_call": "check(add)",
}


def test_grade_evalplus(sandbox, tmp_path):
    ok = G.run_coro(G.grade_evalplus("def add(a, b):\n    return a + b\n", HE_REC, sandbox,
                                     workspace_root=str(tmp_path)))
    assert ok["correct"], ok
    body_only = G.run_coro(G.grade_evalplus("    return a + b\n", HE_REC, sandbox,
                                            workspace_root=str(tmp_path)))
    assert body_only["correct"]
    wrong = G.run_coro(G.grade_evalplus("def add(a, b):\n    return a - b\n", HE_REC, sandbox,
                                        workspace_root=str(tmp_path)))
    assert not wrong["correct"]
    hack = G.run_coro(G.grade_evalplus("import sys\ndef add(a, b):\n    return 0\nsys.exit(0)\n",
                                       HE_REC, sandbox, workspace_root=str(tmp_path)))
    assert not hack["correct"]


def test_grade_contains_all():
    assert G.grade_contains_all("numbers 123 and 456", ["123", "456"]) == 1.0
    assert G.grade_contains_all("only 123", ["123", "456"]) == 0.5


def test_ifeval_grader():
    pytest.importorskip("lm_eval.tasks.ifeval.utils")
    rec = {"key": 1, "prompt": "Write without commas.", "instruction_id_list": ["punctuation:no_comma"],
           "kwargs": [{}]}
    assert G.grade_ifeval("no commas here", rec)["prompt_level_strict_acc"]
    assert not G.grade_ifeval("a, b", rec)["prompt_level_strict_acc"]


# --------------------------------------------------------------------------- tasks + runner


def test_task_prompts():
    m = get_task("math500").build({"problem": "1+1?"}, "chat")
    assert m.messages[0]["content"].endswith("\\boxed{}.")
    f = get_task("aime24").build({"problem": "P?"}, "fewshot")
    assert f.text.count("Problem:") == 5 and f.text.endswith("Solution:\n") and f.stop
    g = get_task("gpqa_diamond").build({"question": "Q", "choices": ["w", "x", "y", "z"]}, "chat")
    assert "A) w\nB) x\nC) y\nD) z" in g.messages[0]["content"]
    b = get_task("bfcl").build({"messages": [{"role": "user", "content": "hi"}],
                                "functions": [{"name": "f", "parameters": {"type": "dict"}}]}, "chat")
    assert b.messages[0]["role"] == "system" and b.tools[0]["function"]["name"] == "f"
    lcb = get_task("livecodebench").build({"content": "C", "starter_code": "class Solution:"}, "chat")
    assert "starter code" in lcb.messages[1]["content"]
    he = get_task("humanevalplus").build({"prompt_code": "def f():\n", "prompt_text": "def f():\n"},
                                         "complete")
    assert he.text == "def f():\n" and "\ndef " in he.stop
    assert set(TASKS) >= {"aime24", "aime25", "math500", "gpqa_diamond", "livecodebench", "ifeval",
                          "humanevalplus", "mbppplus", "bfcl", "mgsm", "ruler32k"}


def test_suite_profiles_load():
    import yaml

    suite = yaml.safe_load((ROOT / "config/eval_tasks/chat_suite_v1.yaml").read_text())
    for prof in suite["profiles"]:
        runs = runner.load_profile(suite, prof)
        assert runs and len({r.thinking for r in runs}) == 1
    runs = runner.load_profile(suite, "thinking", ["aime24"], limit=3, max_tokens_cap=1024, n_override=2)
    assert runs[0].limit == 3 and runs[0].max_tokens == 1024 and runs[0].n == 2 and runs[0].ks == (1,)
    with pytest.raises(KeyError):
        runner.load_profile(suite, "thinking", ["nope"])


class FakeRenderer:
    def chat(self, messages, tools=None):
        return [1] * (10 + len(messages))

    def text(self, text):
        return [1] * 5

    def count(self, text):
        return len(text.split())


class FakeClient:
    model, max_model_len = "fake", 4096

    def __init__(self):
        self.calls = 0

    def complete(self, ids, n, max_tokens, **kw):
        self.calls += 1
        outs = ["<think>\nhmm\n</think>\n\n\\boxed{204}", "\\boxed{5}\n</think>\n\n\\boxed{7}",
                "<think>\nnever ends", "</think>\n\\boxed{204}"]
        return {"samples": [{"text": outs[i % 4], "finish_reason": "length" if i % 4 == 2 else "stop"}
                            for i in range(n)]}


def test_runner_end_to_end_and_resume(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "aime24.jsonl").write_text("\n".join(json.dumps(
        {"id": f"aime24/{i}", "problem": "p", "answer": "204"}) for i in range(3)) + "\n")
    runs = [runner.TaskRun(task="aime24", n=4, max_tokens=100, ks=(1, 2, 4))]
    client = FakeClient()
    out = tmp_path / "out"
    metrics = runner.run_suite(runs, str(data), out, client, FakeRenderer())
    m = metrics[0]
    assert client.calls == 3 and m["items"] == 3
    assert m["score"] == pytest.approx(0.5)  # samples 0 and 3 correct; 1 wrong; 2 unclosed
    assert m["pass@2"] == pytest.approx(G.pass_at_k(4, 2, 2))
    assert m["think_unclosed_frac"] == pytest.approx(0.25) and m["truncated_frac"] == pytest.approx(0.25)
    assert m["maj@4"] == 1.0
    assert (out / "summary.md").read_text().count("aime24") >= 1
    runner.run_suite(runs, str(data), out, client, FakeRenderer())  # resume: nothing to generate
    assert client.calls == 3
    again = runner.run_suite(runs, str(data), out, None, None, grade_only=True)
    assert again[0]["score"] == pytest.approx(0.5)


def test_runner_prompt_too_long(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "math500.jsonl").write_text(json.dumps({"id": "m/1", "problem": "p", "answer": "1",
                                                    "level": 1}) + "\n")
    client = FakeClient()
    client.max_model_len = 12  # FakeRenderer prompt = 11 tokens
    m = runner.run_suite([runner.TaskRun(task="math500")], str(data), tmp_path / "o", client,
                         FakeRenderer())[0]
    assert m["items_failed"] == 1 and m["items"] == 0 and client.calls == 0


def test_bfcl_metrics_mean_over_categories(tmp_path):
    task = get_task("bfcl")
    graded = [{"id": "a", "group": "simple", "n": 1, "c": 1.0, "grades": [{}], "pass_at_k": {}},
              {"id": "b", "group": "simple", "n": 1, "c": 1.0, "grades": [{}], "pass_at_k": {}},
              {"id": "c", "group": "irrelevance", "n": 1, "c": 0.0, "grades": [{}], "pass_at_k": {}}]
    m = runner.task_metrics(task, graded, runner.TaskRun(task="bfcl"), 3)
    assert m["score"] == pytest.approx(0.5) and m["score_items"] == pytest.approx(2 / 3)


def test_ruler_lite_deterministic():
    import prepare_chat_data as P

    a, b = P.ruler_lite(n_per=2, noise_reps=50), P.ruler_lite(n_per=2, noise_reps=50)
    assert a == b and len(a) == 8
    for r in a:
        assert all(e in r["context"] for e in r["expected"])


# --------------------------------------------------------------------------- MN5 launcher + scripts


def test_shell_scripts_parse():
    import subprocess

    for s in ("chat_eval_node.sh", "chat_job.sh", "jupiter_chat_eval.sbatch"):
        assert subprocess.run(["bash", "-n", str(EVALS / s)]).returncode == 0, s


@pytest.mark.skipif(not (ROOT / "oellm_autoexp").is_dir(), reason="needs the autoexp package")
def test_chat_launch_composes_in_a_run_autoexp_dry_run(tmp_path):
    import os
    import subprocess

    sys.path.insert(0, str(ROOT / "scripts" / "evals"))
    import chat_launch
    import yaml

    spec = yaml.safe_load((ROOT / "config/evals/chat_suite_mn5.yaml").read_text())
    spec = chat_launch.apply_sets(spec, ["model.path=/gpfs/x/hf_exports/amb_1", "model.label=amb_1",
                                         "profiles=[base, thinking]", f"out_root={tmp_path}/out"])
    chat_launch.validate(spec)
    d = tmp_path / "launch"
    chat_launch.render(spec, d)
    job = json.loads((d / "job.json").read_text())
    assert job["profiles"] == ["base", "thinking"] and job["env"]["VLLM_DP"] == "4"
    r = subprocess.run([sys.executable, "scripts/run_autoexp.py", "--dry-run", "--dry-run-root", str(tmp_path / "dry"),
                        "-C", str(d), "--config-name", "launch"], cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    sb = next((tmp_path / "dry").rglob("job.sbatch")).read_text()
    assert f"scripts/posttrain/evals/chat_job.sh {d}/job.json" in sb
    with pytest.raises(SystemExit):
        chat_launch.validate(chat_launch.apply_sets(dict(spec), ["model.kind=bad"]))


class ChunkClient:
    """Fake server: each sample is the word list 'w0 w1 ... w9 \\boxed{4}' (one token per word);
    returns token ids; ``die_after`` requests later it stops answering (a killed login server)."""
    model, max_model_len = "fake", 4096

    def __init__(self, die_after=None):
        self.calls, self.die_after, self.alive = 0, die_after, True

    def healthy(self):
        return self.alive

    def complete(self, ids, *, n, max_tokens, extra=None, **kw):
        assert n == 1 and extra and extra.get("return_token_ids")
        if self.die_after is not None and self.calls >= self.die_after:
            self.alive = False
            raise ConnectionError("server gone")
        self.calls += 1
        words = [f"w{i} " for i in range(10)] + ["\\boxed{4}"]
        pos = len(ids) - 11  # FakeRenderer prompt = 11 tokens
        chunk = words[pos:pos + max_tokens]
        fin = "stop" if pos + len(chunk) >= len(words) else "length"
        return {"samples": [{"text": "".join(chunk), "finish_reason": fin,
                             "token_ids": [100 + pos + i for i in range(len(chunk))]}]}


def test_runner_chunked_generation_resumes_after_server_loss(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "aime24.jsonl").write_text("\n".join(json.dumps(
        {"id": f"a/{i}", "problem": "2+2", "answer": "4"}) for i in range(2)))
    runs = [runner.TaskRun(task="aime24", n=2, max_tokens=64, chunk_tokens=4, thinking=False)]
    out = tmp_path / "out"
    dying = ChunkClient(die_after=5)  # 4 samples x 3 segments = 12 requests needed
    with pytest.raises(runner.ServerLost):
        runner.run_suite(runs, str(data), out, dying, FakeRenderer(), concurrency_seqs=1)
    assert (out / "aime24" / "partial.jsonl").exists()
    fresh = ChunkClient()
    m = runner.run_suite(runs, str(data), out, fresh, FakeRenderer(), concurrency_seqs=1)[0]
    assert dying.calls + fresh.calls == 12  # no segment generated twice
    assert m["items"] == 2 and m["score"] == pytest.approx(1.0)
    rows = [json.loads(x) for x in (out / "aime24" / "samples.jsonl").read_text().splitlines()]
    assert all(s["text"].endswith("\\boxed{4}") and s["completion_tokens"] == 11
               for r in rows for s in r["samples"])
    assert not (out / "aime24" / "partial.jsonl").exists()


@pytest.mark.parametrize("text,want", [
    ("Answer: B", "B"), ("**Answer:** C", "C"), ("Answer: $\\text{D}$", "D"), ("answer: a", "A"),
    ("The answer is a bit unclear.\nAnswer: (C)", "C"), ("The answer is a bit unclear.", None),
    ("so the answer is B.", "B"), ("\\boxed{\\text{A}}", "A"), ("Answer: Both are wrong", None),
    ("Final Answer: $\\boxed{B}$", "B"), ("Answer: c.", "C")])
def test_extract_choice_letter_case(text, want):
    assert G.extract_choice(text) == want


def test_extract_choice_option_text_fallback():
    opts = ["D4h", "D∞h", "C2v", "C2"]
    assert G.extract_choice("so it is C2v.\n\nAnswer: C2v\n\nAnswer: C2v", options=opts) == "C"
    assert G.extract_choice("Answer: $\\text{C2}$", options=opts) == "D"
    assert G.extract_choice("Answer: None of the above", options=opts) is None
    assert G.extract_choice("Answer: C2v") is None  # without options: no guess from "C2v"


@pytest.mark.parametrize("answer,gold,ok", [
    ("The roots are\n$$\n\\boxed{3}, \\boxed{5}, \\boxed{7}\n$$", "3, 5, 7", True),
    ("$$\n\\boxed{-2} \\quad \\text{and} \\quad \\boxed{1}\n$$", "-2,1", True),
    ("\\boxed{3 + 2\\sqrt{2}}, \\boxed{3 - 2\\sqrt{2}}", "3 \\pm 2 \\sqrt{2}", True),
    ("First \\boxed{2}. Long derivation follows here, much more than forty characters. Final \\boxed{5}", "2, 5", False),
    ("\\boxed{7}", "3, 5, 7", False),
])
def test_grade_math_boxed_groups(answer, gold, ok):
    assert G.grade_math(answer, gold)[0] is ok
