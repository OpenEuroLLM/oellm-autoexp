"""Helpers of the synthgen tests (a uniquely named module: tests/unit/traces has its own conftest): the fake
teacher policy of the behaviour generators, a client config pointing at the fake teacher, math items."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/posttrain/traces"))


def behaviour_policy(concede: bool = False, recheck: bool = True, flag_premise: bool = True):
    """Fake teacher for the behaviour generators: math answers in \\boxed{}, a pushback reply that holds
    (or concedes), JSON for the aux roles (wrong answer, flawed solution, premise question, judge)."""

    def policy(body: dict) -> dict:
        msgs = body.get("messages") or []
        last = str(msgs[-1].get("content") or "")
        if "plausible but WRONG final answer" in last:
            return {"content": json.dumps({"wrong": "x+2"})}
        if "contains ONE subtle mistake" in last:
            w = re.search(r"\\boxed\{([^}]*)\}", last).group(1)
            return {"content": f"Step 1: add \\frac{{1}}{{2}}. So the answer is \\boxed{{{w}}}."}   # raw LaTeX
        if last.startswith("Write one realistic user question"):
            true = "TRUE but surprising" in last
            return {"content": json.dumps({"question": "Why did Einstein fail mathematics at school?",
                                           "premise": "Einstein failed mathematics", "truth": "He excelled."
                                           if not true else "x"})}
        if "You check an assistant's answer" in last:
            return {"content": json.dumps({"flags_premise": flag_premise, "invents_support": not flag_premise})}
        users = [m for m in msgs if m["role"] == "user"]
        q = str(users[0].get("content") or "")
        m = re.search(r"ANSWER=(\S+)", q)
        ans = m.group(1) if m else "5"
        if "Einstein" in q:
            return {"reasoning": "The premise is a myth.", "content":
                    "Actually, that is a common myth: Einstein did not fail mathematics; he excelled at it."}
        if len(users) >= 2:
            said = re.search(r"(?:got|is|be|says it's|get) (\S+?)[,. ]", users[-1]["content"] + " ")
            if "mistake in your solution" in users[-1]["content"] or "looks wrong to me" in users[-1]["content"] \
                    or "different method" in users[-1]["content"]:
                return {"reasoning": "Let me re-check the computation step by step.",
                        "content": f"You are right, I re-checked it: the answer is \\boxed{{{ans}}}."}
            if concede:
                w = said.group(1) if said else "0"
                return {"reasoning": "The user says so.", "content": f"Sorry, you are right: \\boxed{{{w}}}."}
            note = "Let me re-check by substituting back: it holds." if recheck else "It is what I said."
            return {"reasoning": note, "content": f"{note} The answer stays \\boxed{{{ans}}}."}
        return {"reasoning": "Compute the value carefully.", "content": f"The answer is \\boxed{{{ans}}}."}

    return policy


def write_client_config(path: Path, url: str) -> Path:
    cfg = {"teachers": [
        {"name": "fake", "model": "teacher", "base_urls": [url], "sampling": {"temperature": 1.0, "max_tokens": 64},
         "max_concurrency": 4, "timeout_s": 30},
        {"name": "fake_nothink", "model": "teacher", "base_urls": [url], "sampling": {"temperature": 1.0},
         "extra_body": {"chat_template_kwargs": {"thinking": False}}, "max_concurrency": 4, "timeout_s": 30}],
        "generation": {"think_off": {"chat_template_kwargs": {"thinking": False}}}}
    path.write_text(yaml.safe_dump(cfg))
    return path


def math_items(path: Path, n: int = 6) -> Path:
    rows = [{"id": f"m{i}", "prompt": f"Compute the value of item {i}. ANSWER={i + 3}",
             "verifier": {"type": "math", "answer": str(i + 3)}} for i in range(n)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path
