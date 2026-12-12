"""Offline graders: math equivalence, multiple choice, numbers, IFEval, BFCL AST, code (RL
sandbox), pass@k.

- Math: ``oellm_autoexp.rl.rewards.math_verifier`` (HF math_verify when installed, else the
  stdlib + sympy fallback); the answer is the last ``\\boxed{}`` of the visible answer, else
  "the answer is X".
- IFEval: lm-eval's ``ifeval`` instruction registry (Google's reference checks), imported lazily.
- BFCL: an AST checker in the style of BFCL v3 (simple / multiple / parallel / parallel_multiple /
  irrelevance): function names, no unknown parameters, required parameters present, values in
  the allowed list after BFCL's string normalisation.
- Code: LiveCodeBench (stdin and functional tests) and EvalPlus (HumanEval+ / MBPP+) run in
  ``oellm_autoexp.rl.sandbox`` (no network, rlimits, Landlock / seccomp where available).
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import pickle
import re
import secrets
import zlib
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

from oellm_autoexp.rl.rewards import math_verifier as mv

from .parsers import ToolCall

# --------------------------------------------------------------------------- pass@k


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al. 2021) from n samples with c correct."""
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def majority_correct(answers: Sequence[str | None], correct: Sequence[bool]) -> bool | None:
    """Whether the most frequent extracted answer (normalised string) is a correct one."""
    keyed = [(mv.normalize(a), ok) for a, ok in zip(answers, correct) if a]
    if not keyed:
        return False if answers else None
    counts = Counter(k for k, _ in keyed)
    top = counts.most_common(1)[0][0]
    return any(ok for k, ok in keyed if k == top)


# --------------------------------------------------------------------------- math / numbers

_FINAL_IS = re.compile(r"final answer is\s*\$?(.+?)\$?\s*(?:\.\s*I hope it is correct|$)",
                       re.IGNORECASE | re.MULTILINE)


def extract_math_answer(text: str) -> str | None:
    """Last \\boxed{}, else Minerva's "The final answer is $X$", else "answer is X"."""
    boxed = mv.extract_boxed(text)
    if boxed is not None:
        return boxed
    m = list(_FINAL_IS.finditer(text))
    if m:
        return m[-1].group(1).strip().rstrip(".").strip("$ ")
    return mv.extract_answer(text)


_BOX_SEP = re.compile(r"^(?:[\s,;$]|\\quad|\\qquad|\\text\{\s*(?:and|or)\s*\}|\band\b|\bor\b|\\,)*$")


def boxed_group(text: str) -> str | None:
    """Several answers boxed one after another ("\\boxed{3}, \\boxed{5}, \\boxed{7}" or "\\boxed{-2} \\quad
    \\text{and} \\quad \\boxed{1}"): their contents joined with ", "; None for a single last box."""
    spans = []
    for m in re.finditer(r"\\boxed\s*\{", text):
        got = mv._balanced(text, m.end() - 1)
        if got is not None:
            spans.append((m.start(), got[1], got[0].strip()))
    if len(spans) < 2:
        return None
    group = [spans[-1]]
    for prev in reversed(spans[:-1]):
        gap = text[prev[1]:group[0][0]]
        if len(gap) > 40 or not _BOX_SEP.match(gap):
            break
        group.insert(0, prev)
    return ", ".join(c for _, _, c in group) if len(group) > 1 else None


def _gold_variants(gold: str) -> list[str]:
    """``a \\pm b`` also as the pair ``a + b, a - b``."""
    out = [gold]
    if gold.count("\\pm") == 1:
        out.append(gold.replace("\\pm", "+") + ", " + gold.replace("\\pm", "-"))
    return out


def grade_math(answer: str, gold: str) -> tuple[bool, str | None]:
    pred = extract_math_answer(answer)
    if pred is None:
        return False, None
    golds = _gold_variants(str(gold))
    if any(mv.answers_equivalent(pred, g) for g in golds):
        return True, pred
    group = boxed_group(answer)  # several boxed answers in a row: compare them as one tuple
    if group is not None and any(mv.answers_equivalent(group, g) for g in golds):
        return True, group
    return False, pred


_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def grade_number(answer: str, gold: float | int | str) -> tuple[bool, str | None]:
    """MGSM: the boxed answer (or the last number in the answer) equals the gold number."""
    pred = mv.extract_boxed(answer)
    if pred is None:
        m = _NUMBER.findall(answer)
        pred = m[-1] if m else None
    if pred is None:
        return False, None
    try:
        g = float(str(gold).replace(",", ""))
    except ValueError:
        return bool(mv.answers_equivalent(pred, str(gold))), pred
    num = mv.normalize(pred).replace(",", "")
    try:
        return math.isclose(float(num), g, rel_tol=0, abs_tol=1e-6), pred
    except ValueError:
        return bool(mv.answers_equivalent(pred, str(gold))), pred


# --------------------------------------------------------------------------- multiple choice

# The option letter itself is matched case-sensitively (upper case), except when it stands alone on an
# "Answer:" line: a case-insensitive letter made "the answer is a bit ..." extract "A".
_MC_PATTERNS = (
    re.compile(r"(?i:answer)[ \t]*(?i:is)?[ \t]*[:：][ \t]*\**[ \t]*\$?(?:\\text(?:bf)?\{)?\(?([A-J])\)?\b"),
    re.compile(r"(?im)^[ \t]*\**answer\**[ \t]*[:：][ \t]*\**\(?([a-j])\)?\**[ \t]*\.?[ \t]*$"),
    re.compile(r"\\boxed\{\s*(?:\\text(?:bf)?\{)?\s*\(?([A-J])\)?\s*\}?\s*\}"),
    re.compile(r"(?i:answer is)[ \t]*\**[ \t]*\(?([A-J])\)?\b"),
    re.compile(r"(?i:option|choice)[ \t]+\(?([A-J])\)?\b(?: is correct)"),
)


_ANSWER_LINE = re.compile(r"(?i)answer[ \t]*(?:is)?[ \t]*[:：][ \t]*(.+)")


def _norm_option(t: str) -> str:
    t = re.sub(r"\\text\{([^{}]*)\}|\$", lambda m: m.group(1) or "", t)
    return re.sub(r"[\s*`.]+", "", t).lower()


def extract_choice(text: str, letters: str = "ABCD", options: Sequence[str] | None = None) -> str | None:
    """The chosen option letter: last "Answer: X", else \\boxed{X}, else "answer is X". With ``options``,
    an "Answer: <option text>" line (no letter) is mapped to the letter of the one option it equals."""
    for pat in _MC_PATTERNS:
        hits = [h for h in pat.findall(text) if h.upper() in letters]
        if hits:
            return hits[-1].upper()
    stripped = text.strip().rstrip(".").strip("*() ")
    if len(stripped) == 1 and stripped.upper() in letters:
        return stripped.upper()
    if options:
        lines = _ANSWER_LINE.findall(text)
        if lines:
            ans = _norm_option(lines[-1])
            hit = [letters[i] for i, o in enumerate(options[: len(letters)]) if ans and _norm_option(str(o)) == ans]
            if len(hit) == 1:
                return hit[0]
    return None


# --------------------------------------------------------------------------- IFEval


def grade_ifeval(response: str, rec: Mapping[str, Any]) -> dict[str, Any]:
    """lm-eval's IFEval scoring of one response (strict and loose, prompt and instruction level)."""
    try:
        from lm_eval.tasks.ifeval.utils import process_results
    except ImportError as e:  # pragma: no cover - depends on the env
        raise RuntimeError("IFEval grading needs lm_eval (+ langdetect, nltk punkt, immutabledict) "
                           "in the harness env") from e
    doc = {"key": rec.get("key", 0), "prompt": rec["prompt"],
           "instruction_id_list": list(rec["instruction_id_list"]),
           "kwargs": [dict(k) if k else {} for k in rec["kwargs"]]}
    # lm-eval passes None kwargs through; the registry rejects unknown keys with None values
    doc["kwargs"] = [{k: v for k, v in kw.items() if v is not None} for kw in doc["kwargs"]]
    return process_results(doc, [response])


# --------------------------------------------------------------------------- BFCL AST


def _bfcl_norm_str(s: str) -> str:
    return re.sub(r"[ ,./\-_*^]", "", s).lower()


def _value_match(value: Any, allowed: Any) -> bool:
    if isinstance(allowed, str):
        return isinstance(value, str) and _bfcl_norm_str(value) == _bfcl_norm_str(allowed)
    if isinstance(allowed, bool) or isinstance(value, bool):
        return type(allowed) is type(value) and allowed == value
    if isinstance(allowed, (int, float)):
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                return False
        return isinstance(value, (int, float)) and math.isclose(float(value), float(allowed),
                                                                rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(allowed, (list, tuple)):
        return (isinstance(value, (list, tuple)) and len(value) == len(allowed)
                and all(_value_match(v, a) for v, a in zip(value, allowed)))
    if isinstance(allowed, dict):
        if not isinstance(value, dict):
            return False
        for key, opts in allowed.items():
            opts = opts if isinstance(opts, list) else [opts]
            if key not in value:
                if "" in opts or None in opts:
                    continue
                return False
            if not any(_value_match(value[key], o) for o in opts if o != ""):
                return False
        return all(k in allowed for k in value)
    if allowed is None:
        return value is None
    return value == allowed


def bfcl_call_matches(call: ToolCall, expected: Mapping[str, Mapping[str, list]]) -> bool:
    """One parsed call against one ground-truth entry {func_name: {param: [allowed values]}}."""
    (fname, params), = expected.items()
    if call.name != fname and call.name.replace("_", ".") != fname.replace("_", "."):
        return False
    for key in call.arguments:
        if key not in params:
            return False
    for key, opts in params.items():
        optional = "" in opts
        if key not in call.arguments:
            if optional:
                continue
            return False
        val = call.arguments[key]
        if not any(_value_match(val, o) for o in opts if not (o == "" and optional)):
            return False
    return True


def grade_bfcl(calls: Sequence[ToolCall], ground_truth: Sequence[Mapping] | None, category: str,
               malformed: int = 0) -> bool:
    """BFCL v3 AST categories. ``irrelevance``: correct iff no (valid or malformed) call."""
    if category == "irrelevance":
        return not calls and malformed == 0
    gt = list(ground_truth or [])
    if malformed or len(calls) != len(gt):
        return False
    if category in ("simple", "multiple"):
        return bfcl_call_matches(calls[0], gt[0])
    # parallel: order-free one-to-one matching (small n, so augmenting paths are cheap)
    match_of: dict[int, int] = {}

    def augment(ci: int, seen: set[int]) -> bool:
        for gi, exp in enumerate(gt):
            if gi in seen or not bfcl_call_matches(calls[ci], exp):
                continue
            seen.add(gi)
            if gi not in match_of or augment(match_of[gi], seen):
                match_of[gi] = ci
                return True
        return False

    return all(augment(ci, set()) for ci in range(len(calls)))


_BFCL_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string",
               "list": "array", "integer": "integer", "boolean": "boolean", "string": "string",
               "array": "array", "number": "number", "object": "object"}


def bfcl_tool_schema(fn: Mapping[str, Any]) -> dict[str, Any]:
    """BFCL function doc -> OpenAI tool JSON ({"type": "function", "function": {...}}) with
    JSON-schema types (BFCL writes dict / float / tuple / any)."""

    def conv(node: Any) -> Any:
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if k == "type" and isinstance(v, str):
                    out[k] = _BFCL_TYPES.get(v, v)
                else:
                    out[k] = conv(v)
            return out
        if isinstance(node, list):
            return [conv(x) for x in node]
        return node

    return {"type": "function", "function": {"name": fn["name"],
                                             "description": fn.get("description", ""),
                                             "parameters": conv(fn.get("parameters", {}))}}


# --------------------------------------------------------------------------- code

_FENCE = re.compile(r"```([\w+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str | None:
    """Last ```python block (else the last fenced block; else an unterminated final block)."""
    blocks = _FENCE.findall(text)
    if blocks:
        py = [c for lang, c in blocks if lang.lower() in ("python", "py", "python3")]
        return (py or [c for _, c in blocks])[-1]
    m = re.search(r"```(?:python|py)?[ \t]*\r?\n(.*)\Z", text, re.DOTALL)
    return m.group(1) if m else None


LCB_IMPORTS = (
    "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\n"
    "from heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\n"
    "from random import *\nfrom statistics import *\nfrom itertools import *\n"
    "from functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\n"
    "from json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\n"
    "import datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\n"
    "import random\nimport statistics\nimport itertools\nimport functools\nimport operator\n"
    "import io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"
)

LCB_FUNCTIONAL_RUNNER = r'''
def __oellm_lcb_main():
    import json as _j, signal as _s, sys as _y
    nonce, func, per_test = _y.argv[1], _y.argv[2], float(_y.argv[3])
    with open("tests.json", encoding="utf-8") as fh:
        inputs = _j.load(fh)
    def _alarm(*_):
        raise TimeoutError("per-test time limit")
    _s.signal(_s.SIGALRM, _alarm)
    outs = []
    for raw in inputs:
        args = [_j.loads(line) for line in raw.split("\n") if line.strip()]
        _s.setitimer(_s.ITIMER_REAL, per_test)
        try:
            cls = globals().get("Solution")
            fn = getattr(cls(), func) if cls is not None else globals()[func]
            res = fn(*args)
            outs.append({"ok": True, "out": _j.loads(_j.dumps(res))})
        except BaseException as e:  # noqa: BLE001 - report and stop
            outs.append({"ok": False, "err": repr(e)[:300]})
            break
        finally:
            _s.setitimer(_s.ITIMER_REAL, 0)
    _y.stdout.write("\n" + nonce + _j.dumps(outs) + "\n")
    _y.stdout.flush()

__oellm_lcb_main()
'''


def decode_lcb_tests(rec: Mapping[str, Any]) -> list[dict[str, str]]:
    """Public + private test cases of a LiveCodeBench record (private: base64(zlib(pickle(json))))."""
    tests = json.loads(rec["public_test_cases"]) if rec.get("public_test_cases") else []
    priv = rec.get("private_test_cases")
    if priv:
        try:
            tests += json.loads(priv)
        except (json.JSONDecodeError, TypeError):
            tests += json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv.encode()))))
    return tests


def _tok_equal(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        fa, fb = float(a), float(b)
    except ValueError:
        return False
    return math.isclose(fa, fb, rel_tol=1e-6, abs_tol=1e-6)


def lcb_output_equal(got: str, expected: str) -> bool:
    """Line-wise after stripping; tokens compared exactly or as floats (1e-6)."""
    g = [ln.strip() for ln in got.strip().splitlines()]
    e = [ln.strip() for ln in expected.strip().splitlines()]
    if g == e:
        return True
    if len(g) != len(e):
        return False
    for lg, le in zip(g, e):
        tg, te = lg.split(), le.split()
        if len(tg) != len(te) or not all(_tok_equal(x, y) for x, y in zip(tg, te)):
            return False
    return True


def make_sandbox(require: Sequence[str] | None = None, workspace_root: str | None = None,
                 max_concurrency: int | None = None):
    """The eval sandbox: the harness's own interpreter (numpy etc.), big output cap."""
    import os
    import sys

    from oellm_autoexp.rl.sandbox import Sandbox, SandboxConfig

    ro = sorted({p for p in (sys.prefix, sys.base_prefix, os.path.dirname(os.path.realpath(
        sys.executable))) if p and not p.startswith(("/usr", "/bin"))})
    cfg = SandboxConfig(
        timeout_s=30.0, cpu_time_s=60, memory_mb=8192, file_size_mb=256,
        max_output_bytes=1 << 26, extra_ro_paths=tuple(ro), python=sys.executable,
        env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
             "PYTHONHASHSEED": "0"},
        workspace_root=workspace_root,
        require=tuple(require) if require is not None else ("net", "fs"),
        **({"max_concurrency": max_concurrency} if max_concurrency else {}),
    )
    return Sandbox(cfg)


async def grade_lcb(code: str | None, rec: Mapping[str, Any], sandbox, per_test_s: float = 6.0,
                    workspace_root: str | None = None) -> dict[str, Any]:
    """Pass iff every public + private test passes (stops at the first failure)."""
    from oellm_autoexp.rl.sandbox import Workspace

    if not code:
        return {"correct": False, "error": "no code block"}
    tests = decode_lcb_tests(rec)
    if not tests:
        return {"correct": False, "error": "no tests"}
    functional = tests[0].get("testtype") == "functional"
    with Workspace.create(workspace_root, prefix="lcb_") as ws:
        if functional:
            meta = rec.get("metadata") or {}
            meta = json.loads(meta) if isinstance(meta, str) else meta
            func = meta.get("func_name")
            if not func:
                return {"correct": False, "error": "no func_name"}
            nonce = secrets.token_hex(12)
            (ws.root / "program.py").write_text(LCB_IMPORTS + code + "\n" + LCB_FUNCTIONAL_RUNNER,
                                                encoding="utf-8")
            (ws.root / "tests.json").write_text(json.dumps([t["input"] for t in tests]),
                                                encoding="utf-8")
            budget = min(30.0 + per_test_s * len(tests), 600.0)
            res = await sandbox.run([sandbox.python, "-u", "program.py", nonce, func,
                                     str(per_test_s)], ws, timeout=budget)
            line = next((ln for ln in reversed(res.stdout.splitlines()) if ln.startswith(nonce)),
                        None)
            if line is None:
                return {"correct": False, "error": "no result", "timed_out": res.timed_out,
                        "stderr": res.stderr[-1000:]}
            outs = json.loads(line[len(nonce):])
            for i, (t, o) in enumerate(zip(tests, outs)):
                if not o.get("ok"):
                    return {"correct": False, "failed_test": i, "error": o.get("err")}
                if o["out"] != json.loads(t["output"]):
                    return {"correct": False, "failed_test": i, "error": "wrong answer"}
            if len(outs) < len(tests):
                return {"correct": False, "failed_test": len(outs), "error": "incomplete"}
            return {"correct": True, "n_tests": len(tests)}
        (ws.root / "solution.py").write_text(LCB_IMPORTS + code, encoding="utf-8")
        for i, t in enumerate(tests):
            res = await sandbox.run([sandbox.python, "-u", "solution.py"], ws, stdin=t["input"],
                                    timeout=per_test_s)
            if res.timed_out:
                return {"correct": False, "failed_test": i, "error": "time limit"}
            if res.returncode != 0:
                return {"correct": False, "failed_test": i, "error": "runtime error",
                        "stderr": res.stderr[-500:]}
            if not lcb_output_equal(res.stdout, t["output"]):
                return {"correct": False, "failed_test": i, "error": "wrong answer"}
        return {"correct": True, "n_tests": len(tests)}


async def grade_evalplus(code: str | None, rec: Mapping[str, Any], sandbox,
                         timeout_s: float = 60.0, workspace_root: str | None = None
                         ) -> dict[str, Any]:
    """HumanEval+ / MBPP+: base + plus inputs in one program (EvalPlus' HF ``test`` field),
    through the RL code verifier's nonce harness (an early exit(0) does not pass)."""
    from oellm_autoexp.rl.rewards.code_tests import code_reward

    if not code:
        return {"correct": False, "error": "no code block"}
    entry = rec.get("entry_point")
    if rec.get("prompt_code") and entry and not re.search(rf"def\s+{re.escape(entry)}\s*\(", code):
        code = rec["prompt_code"] + code  # a body-only completion
    tests = rec["test"]
    if rec.get("check_call"):
        tests = tests + "\n" + rec["check_call"] + "\n"
    if rec.get("test_imports"):
        code = "\n".join(rec["test_imports"]) + "\n" + code
    reward, info = await code_reward(f"```python\n{code}\n```",
                                     {"mode": "assert", "tests": tests, "timeout_s": timeout_s},
                                     sandbox, workspace_root)
    return {"correct": reward >= 1.0, **{k: v for k, v in info.items() if k != "stderr"},
            "stderr": info.get("stderr", "")[-500:]}


# --------------------------------------------------------------------------- RULER-lite


def grade_contains_all(answer: str, expected: Iterable[str]) -> float:
    """RULER string_match_all: fraction of the expected strings present in the answer."""
    exp = list(expected)
    if not exp:
        return 0.0
    low = answer.lower()
    return sum(1 for e in exp if e.lower() in low) / len(exp)


def run_coro(coro):
    """Run a coroutine from sync code (one event loop per call)."""
    return asyncio.run(coro)
