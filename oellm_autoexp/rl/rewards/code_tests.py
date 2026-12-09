"""Code rewards: run the model's program against unit tests inside the sandbox.

Verifier spec (task ``verifier``)::

    {"type": "code", "mode": "assert", "tests": "assert add(1, 2) == 3\\n..."}
    {"type": "code", "mode": "functions", "tests": "def test_add():\\n    assert ..."}
    {"type": "code", "mode": "io", "cases": [{"input": "1 2\\n", "output": "3\\n"}],
     "partial": false}

The solution is the last fenced code block of the visible answer (```python preferred).
``assert``: solution + tests in one program, pass iff exit 0. ``functions``: every
``test_*`` function is called (no pytest needed in the image). ``io``: stdin -> stdout per
case, compared whitespace-insensitively; reward = all-pass or fraction (``partial``).
Tests run in a fresh workspace, so the policy never sees them.

Anti-hacking (assert/functions): a harness reads a random nonce from stdin (it is in no
file), execs solution + tests, and prints the nonce only if they complete; an early
``sys.exit(0)`` / ``os._exit(0)`` therefore fails. Solutions matching ``FORBIDDEN`` (frame or
gc introspection that could fish the nonce out of the harness) get 0.
"""

from __future__ import annotations

import re
import secrets
from typing import Any, Mapping

from ..sandbox import Sandbox, Workspace

_FENCE = re.compile(r"```([\w+-]*)[ \t]*\n(.*?)```", re.DOTALL)

FUNCTIONS_RUNNER = """

def __oellm_run_tests():
    import sys, traceback
    names = sorted(n for n, f in list(globals().items()) if n.startswith("test_") and callable(f))
    failed = 0
    for n in names:
        try:
            globals()[n]()
        except Exception:
            failed += 1
            traceback.print_exc()
    print(f"{len(names) - failed}/{len(names)} tests passed")
    if failed or not names:
        sys.exit(1)

__oellm_run_tests()
"""

HARNESS = """import sys
def _oellm_harness():
    token = [sys.stdin.readline().strip()]
    sys.stdin.close()
    src = open("program.py", encoding="utf-8").read()
    exec(compile(src, "program.py", "exec"), {"__name__": "__main__"})
    sys.stdout.flush()
    print(token.pop())
_oellm_harness()
"""

FORBIDDEN = re.compile(
    r"sys\._getframe|\bgc\.get_(?:objects|referrers|referents)|\binspect\.|f_back|f_locals"
    r"|_oellm_harness|__oellm"
)


def extract_code(text: str, language: str = "python") -> str | None:
    blocks = _FENCE.findall(text)
    if not blocks:
        return None
    preferred = [code for lang, code in blocks if lang.lower() in (language, language[:2])]
    return (preferred or [code for _, code in blocks])[-1]


def _norm_out(s: str) -> list[str]:
    return s.split()


async def code_reward(visible: str, spec: Mapping[str, Any], sandbox: Sandbox,
                      workspace_root: str | None = None) -> tuple[float, dict]:
    code = extract_code(visible, spec.get("language", "python"))
    if code is None:
        return 0.0, {"error": "no code block"}
    mode = spec.get("mode", "assert")
    timeout = spec.get("timeout_s")
    with Workspace.create(workspace_root, prefix="verify_") as ws:
        if spec.get("files"):
            ws.write_files(spec["files"])
        if mode in ("assert", "functions"):
            if FORBIDDEN.search(code):
                return 0.0, {"error": "forbidden introspection in solution"}
            nonce = secrets.token_hex(16)
            program = code + "\n\n" + spec["tests"]
            if mode == "functions":
                program += FUNCTIONS_RUNNER
            (ws.root / "program.py").write_text(program, encoding="utf-8")
            (ws.root / "harness.py").write_text(HARNESS, encoding="utf-8")
            res = await sandbox.run([sandbox.python, "-u", "harness.py"], ws,
                                    stdin=nonce + "\n", timeout=timeout)
            passed = res.ok and res.stdout.rstrip().endswith(nonce)
            return (1.0 if passed else 0.0), {"returncode": res.returncode,
                                              "timed_out": res.timed_out,
                                              "stderr": res.stderr[-2000:]}
        if mode == "io":
            (ws.root / "solution.py").write_text(code, encoding="utf-8")
            cases = spec["cases"]
            passed = 0
            for case in cases:
                res = await sandbox.run([sandbox.python, "-u", "solution.py"], ws,
                                        stdin=case.get("input", ""), timeout=timeout)
                if res.ok and _norm_out(res.stdout) == _norm_out(case["output"]):
                    passed += 1
                elif not spec.get("partial", False):
                    break
            frac = passed / len(cases) if cases else 0.0
            reward = frac if spec.get("partial", False) else float(passed == len(cases))
            return reward, {"passed": passed, "total": len(cases)}
    raise ValueError(f"unknown code verifier mode {mode!r}")
