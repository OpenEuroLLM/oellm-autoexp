"""Task registry: prepared data file, prompt per style, grader, breakdown key.

Styles:
- ``chat``: the model's chat template (thinking on/off from the run profile);
- ``fewshot``: base-model text prompt (Minerva 4-shot for the math tasks);
- ``complete``: base-model code completion (HumanEval+ prompt continued).

Prepared data (``prepare_chat_data.py``) lives in ``<data_dir>/<task file>``; every record has
an ``id``.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Mapping

from . import graders as G
from .parsers import Parsed, parse_tool_calls

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

GPQA_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your response should be of "
    "the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think "
    "step by step before answering.\n\n{question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}"
)

LCB_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem "
              "specification) and will generate a correct Python program that matches the "
              "specification and passes all tests.")
LCB_FORMAT_STARTER = ("### Format: You will use the following starter code to write the solution "
                      "to the problem and enclose your code within delimiters.\n```python\n"
                      "{starter}\n```\n\n")
LCB_FORMAT_STDIN = ("### Format: Read the inputs from stdin solve the problem and write the answer "
                    "to stdout (do not directly test on the sample inputs). Enclose your code "
                    "within delimiters as follows. Ensure that when the python program runs, it "
                    "reads the inputs, runs the algorithm and writes output to STDOUT.\n"
                    "```python\n# YOUR CODE HERE\n```\n\n")

EVALPLUS_INSTRUCTION = ("Please provide a self-contained Python script that solves the following "
                        "problem in a markdown code block:\n```python\n{prompt}\n```")

BFCL_SYSTEM = ("You are an expert in composing functions. You are given a question and a set of "
               "possible functions. Based on the question, you will need to make one or more "
               "function/tool calls to achieve the purpose. If none of the functions can be used, "
               "point it out and do not make a tool call. To call a function, reply with one "
               "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call> "
               "block per call.")

# lm-eval minerva_math's four fixed exemplars (Lewkowycz et al. 2022)
MINERVA_SHOTS = [
    ("Find the domain of the expression  $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.}",
     "The expressions inside each square root must be non-negative. Therefore, $x-2 \\ge 0$, so "
     "$x\\ge2$, and $5 - x \\ge 0$, so $x \\le 5$. Also, the denominator cannot be equal to zero, "
     "so $5-x>0$, which gives $x<5$. Therefore, the domain of the expression is $\\boxed{[2,5)}$."
     "\nFinal Answer: The final answer is $[2,5)$. I hope it is correct."),
    ("If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12,$ then find "
     "$\\det (\\mathbf{A} \\mathbf{B}).$",
     "We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = "
     "(2)(12) = \\boxed{24}.$\nFinal Answer: The final answer is $24$. I hope it is correct."),
    ("Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights "
     "instead, how many times must Terrell lift them in order to lift the same total weight?",
     "If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2\\cdot 12\\cdot20=480$ "
     "pounds of weight.  If he lifts two 15-pound weights instead for $n$ times, he will lift a "
     "total of $2\\cdot15\\cdot n=30n$ pounds of weight.  Equating this to 480 pounds, we can "
     "solve for $n$:\n\\begin{align*}\n30n&=480\\\\\n\\Rightarrow\\qquad n&=480/30=\\boxed{16}\n"
     "\\end{align*}\nFinal Answer: The final answer is $16$. I hope it is correct."),
    ("If the system of equations\n\n\\begin{align*}\n6x-4y&=a,\\\\\n6y-9x &=b.\n\\end{align*}has "
     "a solution $(x, y)$ where $x$ and $y$ are both nonzero, find $\\frac{a}{b},$ assuming $b$ "
     "is nonzero.",
     "If we multiply the first equation by $-\\frac{3}{2}$, we obtain\n\n$$6y-9x=-\\frac{3}{2}a."
     "$$Since we also know that $6y-9x=b$, we have\n\n$$-\\frac{3}{2}a=b\\Rightarrow\\frac{a}{b}="
     "\\boxed{-\\frac{2}{3}}.$$\nFinal Answer: The final answer is $-\\frac{2}{3}$. I hope it is "
     "correct."),
]
MINERVA_STOP = ["\n\nProblem:", "Problem:"]
CODE_COMPLETE_STOP = ["\nclass ", "\ndef ", "\n#", "\nif __name__", "\nprint("]


@dataclasses.dataclass
class Request:
    """What to send: chat messages (+ tools) rendered by the chat template, or raw text."""
    messages: list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    text: str | None = None
    stop: list[str] | None = None


class Task:
    name = ""
    file = ""
    styles = ("chat",)
    breakdown: str | None = None  # record field for per-group metrics
    is_async = False
    judged = False  # graded by an LLM judge in the runner (runner.JudgeSpec)

    def load(self, data_dir: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
        path = Path(data_dir) / self.file
        recs = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        return recs[:limit] if limit else recs

    def build(self, rec: Mapping[str, Any], style: str) -> Request:
        raise NotImplementedError

    def grade(self, rec: Mapping[str, Any], parsed: Parsed, style: str) -> dict[str, Any]:
        raise NotImplementedError

    def group(self, rec: Mapping[str, Any]) -> str | None:
        return str(rec.get(self.breakdown)) if self.breakdown else None


class MathTask(Task):
    styles = ("chat", "fewshot")

    def __init__(self, name: str, file: str, breakdown: str | None = None):
        self.name, self.file, self.breakdown = name, file, breakdown

    def build(self, rec, style):
        if style == "fewshot":
            shots = "\n\n".join(f"Problem:\n{p}\n\nSolution:\n{s}" for p, s in MINERVA_SHOTS)
            return Request(text=f"{shots}\n\nProblem:\n{rec['problem']}\n\nSolution:\n",
                           stop=MINERVA_STOP)
        return Request(messages=[{"role": "user",
                                  "content": f"{rec['problem']}\n\n{MATH_INSTRUCTION}"}])

    def grade(self, rec, parsed, style):
        ok, pred = G.grade_math(parsed.answer, rec["answer"]) if parsed.scorable else (False, None)
        return {"correct": ok, "pred": pred}


class MGSMTask(Task):
    name, file, breakdown = "mgsm", "mgsm.jsonl", "lang"

    def build(self, rec, style):
        return Request(messages=[{"role": "user",
                                  "content": f"{rec['question']}\n\n{MATH_INSTRUCTION}"}])

    def grade(self, rec, parsed, style):
        if not parsed.scorable:
            return {"correct": False, "pred": None}
        ok, pred = G.grade_number(parsed.answer, rec["answer_number"])
        return {"correct": ok, "pred": pred}


class GPQATask(Task):
    name, file, breakdown = "gpqa_diamond", "gpqa_diamond.jsonl", "domain"

    def build(self, rec, style):
        a, b, c, d = rec["choices"]
        return Request(messages=[{"role": "user", "content": GPQA_TEMPLATE.format(
            question=rec["question"], A=a, B=b, C=c, D=d)}])

    def grade(self, rec, parsed, style):
        pred = G.extract_choice(parsed.answer, options=rec["choices"]) if parsed.scorable else None
        return {"correct": pred == rec["answer_letter"], "pred": pred}


class IFEvalTask(Task):
    name, file = "ifeval", "ifeval.jsonl"
    styles = ("chat", "raw")

    def build(self, rec, style):
        if style == "raw":  # IFEval-raw (base checkpoints): the prompt as plain text, no template
            return Request(text=f"{rec['prompt']}\n\n")
        return Request(messages=[{"role": "user", "content": rec["prompt"]}])

    def grade(self, rec, parsed, style):
        if not parsed.scorable:
            return {"correct": False, "prompt_level_strict_acc": False,
                    "inst_level_strict_acc": [False] * len(rec["instruction_id_list"]),
                    "prompt_level_loose_acc": False,
                    "inst_level_loose_acc": [False] * len(rec["instruction_id_list"])}
        res = G.grade_ifeval(parsed.answer, rec)
        return {"correct": bool(res["prompt_level_strict_acc"]), **res}


class EvalPlusTask(Task):
    styles = ("chat", "complete")
    is_async = True

    def __init__(self, name: str, file: str):
        self.name, self.file = name, file

    def build(self, rec, style):
        if style == "complete":
            return Request(text=rec["prompt_code"], stop=CODE_COMPLETE_STOP)
        return Request(messages=[{"role": "user", "content": EVALPLUS_INSTRUCTION.format(
            prompt=rec["prompt_text"].strip())}])

    async def grade_async(self, rec, parsed, style, sandbox, workspace_root=None):
        if not parsed.scorable:
            return {"correct": False, "error": "thinking not closed"}
        code = (rec["prompt_code"] + parsed.answer) if style == "complete" else \
            G.extract_code(parsed.answer)
        return await G.grade_evalplus(code, rec, sandbox, workspace_root=workspace_root)


class LCBTask(Task):
    name, file, breakdown = "livecodebench", "livecodebench_v6.jsonl", "difficulty"
    is_async = True

    def build(self, rec, style):
        fmt = (LCB_FORMAT_STARTER.format(starter=rec["starter_code"]) if rec.get("starter_code")
               else LCB_FORMAT_STDIN)
        user = (f"### Question:\n{rec['content']}\n\n{fmt}"
                "### Answer: (use the provided format with backticks)\n\n")
        return Request(messages=[{"role": "system", "content": LCB_SYSTEM},
                                 {"role": "user", "content": user}])

    async def grade_async(self, rec, parsed, style, sandbox, workspace_root=None):
        if not parsed.scorable:
            return {"correct": False, "error": "thinking not closed"}
        return await G.grade_lcb(G.extract_code(parsed.answer), rec, sandbox,
                                 workspace_root=workspace_root)


class BFCLTask(Task):
    name, file, breakdown = "bfcl", "bfcl_v3_subset.jsonl", "category"
    styles = ("chat", "raw")

    def build(self, rec, style):
        if style == "raw":  # BFCL in prompt form (base checkpoints): functions + question as plain text
            fns = "\n".join(json.dumps(G.bfcl_tool_schema(f), ensure_ascii=False) for f in rec["functions"])
            user = "\n".join(m["content"] for m in rec["messages"] if m["role"] == "user")
            return Request(text=f"{BFCL_SYSTEM}\n\nAvailable functions:\n{fns}\n\nQuestion: {user}\n\n"
                                "Response:\n", stop=["\n\nQuestion:"])
        msgs = [dict(m) for m in rec["messages"]]
        if not msgs or msgs[0]["role"] != "system":
            msgs.insert(0, {"role": "system", "content": BFCL_SYSTEM})
        return Request(messages=msgs, tools=[G.bfcl_tool_schema(f) for f in rec["functions"]])

    def grade(self, rec, parsed, style):
        if not parsed.scorable:
            return {"correct": False, "calls": [], "malformed": 0}
        calls, bad, _ = parse_tool_calls(parsed.answer)
        ok = G.grade_bfcl(calls, rec.get("ground_truth"), rec["category"], bad)
        return {"correct": ok, "malformed": bad,
                "calls": [{"name": c.name, "arguments": c.arguments} for c in calls]}


class RulerTask(Task):
    name, file, breakdown = "ruler32k", "ruler32k_lite.jsonl", "subtask"

    def build(self, rec, style):
        return Request(messages=[{"role": "user",
                                  "content": f"{rec['context']}\n\n{rec['question']}"}])

    def grade(self, rec, parsed, style):
        score = G.grade_contains_all(parsed.answer, rec["expected"]) if parsed.scorable else 0.0
        return {"correct": score}


class JudgedTask(Task):
    """Open-ended chat prompts judged pairwise against a baseline answer (Arena-Hard-v2 / AlpacaEval style).

    Records: {id, prompt | messages, baseline, [category, lang]}. The runner judges each sample's visible
    answer against ``baseline`` in both orders (``runner.JudgeSpec``); without a judge the items stay pending
    (score None) and ``--grade-only --judge-url ...`` judges them later."""

    def __init__(self, name: str, file: str, breakdown: str | None = "category"):
        self.name, self.file, self.breakdown = name, file, breakdown

    judged = True

    def build(self, rec, style):
        msgs = rec.get("messages") or [{"role": "user", "content": rec["prompt"]}]
        return Request(messages=[dict(m) for m in msgs])

    def grade(self, rec, parsed, style):
        return {"correct": 0.0, "pending_judge": bool(parsed.scorable and parsed.answer.strip())}


TASKS: dict[str, Task] = {t.name: t for t in [
    MathTask("aime24", "aime24.jsonl"),
    MathTask("aime25", "aime25.jsonl"),
    MathTask("math500", "math500.jsonl", breakdown="level"),
    GPQATask(),
    MGSMTask(),
    IFEvalTask(),
    EvalPlusTask("humanevalplus", "humanevalplus.jsonl"),
    EvalPlusTask("mbppplus", "mbppplus.jsonl"),
    LCBTask(),
    BFCLTask(),
    RulerTask(),
    JudgedTask("arenahard_v2", "arenahard_v2.jsonl"),
    JudgedTask("alpacaeval", "alpacaeval.jsonl"),
]}


from .tasks_cap import register as _register_cap  # noqa: E402  (capeval tasks; imports this module)

_register_cap(TASKS)


def get_task(name: str) -> Task:
    try:
        return TASKS[name]
    except KeyError:
        raise KeyError(f"unknown task {name!r}; known: {sorted(TASKS)}") from None
