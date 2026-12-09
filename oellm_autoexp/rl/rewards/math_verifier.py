"""Math final-answer extraction and equivalence.

``math_verify`` (HF) is used when installed (it needs an offline wheel on MN5); otherwise a
stdlib + sympy fallback: normalise LaTeX, compare strings, then numerically (fractions,
percentages, thousands separators), then symbolically by evaluating both expressions at a
few random points (bounded size, no ``simplify`` blow-ups, no signal-based timeouts, so it
is safe in worker threads).
"""

from __future__ import annotations

import math
import random
import re
from fractions import Fraction

try:  # pragma: no cover - not installed locally
    from math_verify import parse as _mv_parse
    from math_verify import verify as _mv_verify

    HAVE_MATH_VERIFY = True
except ImportError:
    HAVE_MATH_VERIFY = False

MAX_EXPR_LEN = 300


def _balanced(text: str, start: int) -> tuple[str, int] | None:
    """Content of the {...} group starting at text[start] == '{'."""
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    return None


def extract_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} / \\fbox{...} (nested braces allowed)."""
    best = None
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        got = _balanced(text, m.end() - 1)
        if got is not None:
            best = got[0]
    if best is None:
        m = list(re.finditer(r"\\boxed ([^\s$]+)", text))
        if m:
            best = m[-1].group(1)
    return None if best is None else best.strip()


def extract_answer(text: str) -> str | None:
    """Final answer: last \\boxed{}, else last <answer>..</answer>, else 'answer is X'."""
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed
    tags = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if tags:
        return tags[-1].strip()
    m = list(re.finditer(r"(?:final answer|answer)\s*(?:is\s*:?|:)\s*\$?([^\n$]+)", text,
                         re.IGNORECASE))
    if m:
        return m[-1].group(1).strip().rstrip(".")
    return None


_REPLACEMENTS = [
    (r"\\left|\\right|\\!|\\,|\\;|\\:|\\quad|\\qquad", ""),
    (r"\\[dt]frac", r"\\frac"),
    (r"\\text\{\s*([^{}]*)\}", r"\1"),
    (r"\\(?:mathrm|textbf|mathbf|operatorname)\{([^{}]*)\}", r"\1"),
    (r"\^\{?\\circ\}?|°", ""),
    (r"\\%|%", "%"),
    (r"\\\$|\$", ""),
    (r"\\cdot|\\times", "*"),
    (r"\\le(?:q)?", "<="),
    (r"\\ge(?:q)?", ">="),
]
_UNITS = r"(?:degrees?|units?|cm|m|km|kg|g|s|seconds?|minutes?|hours?|dollars?|cents?|inches|feet|meters?)"


def normalize(ans: str) -> str:
    s = ans.strip()
    for pat, rep in _REPLACEMENTS:
        s = re.sub(pat, rep, s)
    s = re.sub(rf"\s*{_UNITS}\s*$", "", s)
    s = s.strip().rstrip(".").strip()
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)  # "x = 5" -> "5"
    s = re.sub(r"\s+", "", s)
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    return s


def _to_number(s: str) -> Fraction | None:
    s = s.replace("{", "(").replace("}", ")")
    pct = s.endswith("%")
    if pct:
        s = s[:-1]
    m = re.fullmatch(r"\\frac\((-?\d+)\)\((-?\d+)\)", s) or re.fullmatch(r"(-?\d+)/(-?\d+)", s)
    try:
        if m:
            val = Fraction(int(m.group(1)), int(m.group(2)))
        elif re.fullmatch(r"-?\d+(\.\d+)?(e-?\d+)?", s, re.IGNORECASE):
            val = Fraction(s)
        else:
            return None
    except (ValueError, ZeroDivisionError):
        return None
    return val / 100 if pct else val


def _latex_to_sympy_str(s: str) -> str:
    s = s.replace("{", "(").replace("}", ")")
    for _ in range(5):
        s = re.sub(r"\\frac\(([^()]*(?:\([^()]*\))*[^()]*)\)\(([^()]*(?:\([^()]*\))*[^()]*)\)",
                   r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\[(\d+)\]\(([^()]*)\)", r"((\2)**(1/\1))", s)
        s = re.sub(r"\\sqrt\(([^()]*(?:\([^()]*\))*[^()]*)\)", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt(\d+|[a-z])", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("^", "**").replace("\\infty", "oo")
    s = re.sub(r"\\(sin|cos|tan|log|ln|exp)", r"\1", s)
    s = s.replace("ln(", "log(")
    s = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", s)  # 2x -> 2*x, 2(x) -> 2*(x)
    s = re.sub(r"\)\(", ")*(", s)
    return s


def _sympy_equal(a: str, b: str) -> bool:
    if len(a) > MAX_EXPR_LEN or len(b) > MAX_EXPR_LEN or "\\" in a + b:
        return False
    if re.search(r"\*\*\s*\(?\s*\d{4,}", a + b):  # huge powers
        return False
    try:
        import sympy
        from sympy.parsing.sympy_parser import (implicit_multiplication_application,
                                                parse_expr, standard_transformations)
    except ImportError:  # pragma: no cover
        return False
    tr = standard_transformations + (implicit_multiplication_application,)
    try:
        ea = parse_expr(a, transformations=tr, evaluate=True)
        eb = parse_expr(b, transformations=tr, evaluate=True)
    except Exception:
        return False
    try:
        syms = sorted(ea.free_symbols | eb.free_symbols, key=str)
        if len(syms) > 4:
            return False
        rng = random.Random(0)
        for _ in range(4):
            sub = {s: sympy.Float(rng.uniform(0.5, 2.5)) for s in syms}
            va, vb = complex(ea.evalf(subs=sub)), complex(eb.evalf(subs=sub))
            if not (math.isfinite(va.real) and math.isfinite(vb.real)):
                return False
            if abs(va - vb) > 1e-6 * max(1.0, abs(va), abs(vb)):
                return False
        return True
    except Exception:
        return False


def _split_tuple(s: str) -> list[str] | None:
    if len(s) >= 2 and s[0] in "([" and s[-1] in ")]" and "," in s:
        return [p for p in s[1:-1].split(",")]
    if "," in s and not re.fullmatch(r"-?\d{1,3}(,\d{3})+", s):
        return s.split(",")
    return None


def answers_equivalent(pred: str, gold: str) -> bool:
    if pred is None or gold is None:
        return False
    if HAVE_MATH_VERIFY:  # pragma: no cover
        try:
            g = _mv_parse(f"${gold}$", parsing_timeout=None)
            p = _mv_parse(f"${pred}$", parsing_timeout=None)
            if g and p and _mv_verify(g, p, timeout_seconds=None):
                return True
        except Exception:
            pass
    a, b = normalize(str(pred)), normalize(str(gold))
    if not a:
        return False
    if a == b or a.lower() == b.lower():
        return True
    na, nb = _to_number(a), _to_number(b)
    if na is not None and nb is not None:
        return na == nb or abs(float(na) - float(nb)) <= 1e-9 * max(1.0, abs(float(nb)))
    ta, tb = _split_tuple(a), _split_tuple(b)
    if ta is not None and tb is not None:
        return len(ta) == len(tb) and all(answers_equivalent(x, y) for x, y in zip(ta, tb))
    return _sympy_equal(_latex_to_sympy_str(a), _latex_to_sympy_str(b))


def math_reward(response_visible: str, gold: str, finish_reason: str = "stop",
                think_closed: bool = True, format_reward: float = 0.0) -> float:
    """1.0 if the final answer (after </think>) matches; ``format_reward`` if an answer was
    given but wrong; 0.0 if no answer, the thinking never closed, or generation truncated."""
    if finish_reason == "length" or not think_closed:
        return 0.0
    pred = extract_answer(response_visible)
    if pred is None:
        return 0.0
    return 1.0 if answers_equivalent(pred, gold) else format_reward
