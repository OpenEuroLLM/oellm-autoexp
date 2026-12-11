"""Repository bug-fix tasks: a small clean Python repo with injected bug(s), visible tests in the
workspace, a hidden test suite run after the episode.

    python -m oellm_autoexp.rl.envs.repo_bugfix --n 300 --seed 0 --out repo_bugfix.jsonl \\
        [--val-frac 0.1] [--two-bug-frac 0.2] [--tests-report-frac 0.2]

* **Library**: ``rl/envs/repo_library/<repo>/`` (8 repos written for this project, Apache-2.0):
  the package, ``visible_tests.py`` (-> ``tests/test_<pkg>.py``) and ``hidden_tests.py`` (each
  test's docstring describes the expected behaviour and becomes the bug report).
* **Mutation operators** (AST sites, spliced into the source so the rest keeps its formatting):
  ``cmp`` (< <= > >= == != swapped: off-by-one / wrong condition), ``const`` (small int +-1),
  ``arith`` (``x + 1`` / ``x - 1`` -> ``x``, ``//`` -> ``/``), ``bool`` (and <-> or),
  ``not`` (drop a ``not``), ``guard`` (delete an ``if ...: return/raise`` statement: missing
  edge case), ``api`` (min <-> max, drop ``reverse=True`` / ``.lower()`` / ``.strip()`` /
  ``round(.., n)`` digits, ``.get(k, d)`` -> ``[k]``, ``sorted`` dropped), ``bool_const``
  (``return True`` <-> ``return False``).
* **Kept mutant** = compiles, the hidden suite (visible + hidden tests) fails at least one test
  but not all (localized; no import errors), finishes within 10 s. ``visible_detects`` records
  whether the visible tests already show it.
* **Reward**: ``command`` verifier. After the episode ``.oellm_hidden/`` (runner, visible-test
  copies, hidden tests, a per-task nonce file) is copied in (a planted copy is removed first),
  ``__pycache__`` is deleted, and the runner must print ``OELLM_TESTS_OK <nonce> <n_tests>``:
  it reads and deletes the nonce before importing the package, so ``os._exit(0)`` / skipped
  tests / edited visible tests never pass. Any edit that passes every hidden test is accepted.

Difficulty knobs (``difficulty``): ``n_bugs`` (1 / 2 in different functions), ``report``
(``full``: docstrings of failing hidden tests + the file; ``tests``: only "the test suite
fails", used only when the visible tests detect the bug), ``operators``, ``visible_detects``.
No pytest in the training image: ``run_tests.py`` (stdlib) runs pytest-style test files.
"""

from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
import json
import os
import random
import re
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

LIBRARY = Path(__file__).with_name("repo_library")
HIDDEN_DIR = ".oellm_hidden"

RUN_TESTS = r'''"""Minimal test runner (no pytest needed): python3 run_tests.py [test_dir ...]
(default: tests). Runs every test_* function of every test_*.py file; exit code 0 iff all pass."""
import importlib.util
import os
import sys
import traceback


def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    nonce = None
    nonce_path = os.path.join(here, "nonce")
    if os.path.exists(nonce_path):
        with open(nonce_path) as fh:
            nonce = fh.read().strip()
        os.remove(nonce_path)
    dirs = argv or ["tests"]
    sys.path.insert(0, os.getcwd())
    passed, failed = 0, []
    for d in dirs:
        for name in sorted(os.listdir(d)):
            if not (name.startswith("test_") and name.endswith(".py")):
                continue
            path = os.path.join(d, name)
            try:
                spec = importlib.util.spec_from_file_location("_t_%d_%s" % (len(failed) + passed, name[:-3]), path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            except BaseException:
                failed.append(path + " (import error)")
                print("ERROR importing " + path)
                traceback.print_exc(limit=4)
                continue
            for attr in sorted(vars(mod)):
                fn = getattr(mod, attr)
                if attr.startswith("test_") and callable(fn):
                    try:
                        fn()
                        passed += 1
                    except BaseException:
                        failed.append(name + "::" + attr)
                        print("FAIL " + name + "::" + attr + "  " + (fn.__doc__ or "").strip())
                        traceback.print_exc(limit=4)
    print("%d passed, %d failed" % (passed, len(failed)))
    if nonce and passed and not failed:
        print("OELLM_TESTS_OK %s %d" % (nonce, passed))
    return 1 if failed or not passed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''


# ------------------------------------------------------------------------------- repos
@dataclasses.dataclass
class Repo:
    name: str
    files: dict  # path -> text (package + README), relative to the repo root
    visible: str
    hidden: str

    @property
    def modules(self) -> list[str]:
        return sorted(p for p in self.files if p.endswith(".py") and not p.endswith("__init__.py"))


def load_library(root: Path = LIBRARY) -> list[Repo]:
    repos = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "hidden_tests.py").exists()):
        pkg = d / d.name
        files = {f"{d.name}/{f.name}": f.read_text() for f in sorted(pkg.glob("*.py"))}
        doc = ast.get_docstring(ast.parse(files[f"{d.name}/__init__.py"])) or ""
        files["README.md"] = (f"# {d.name}\n\n{doc}\n\nRun the tests (no pytest needed):\n\n"
                              "    python3 run_tests.py\n")
        repos.append(Repo(d.name, files, (d / "visible_tests.py").read_text(),
                          (d / "hidden_tests.py").read_text()))
    return repos


def docs_of_tests(test_source: str) -> dict[str, str]:
    tree = ast.parse(test_source)
    return {n.name: (ast.get_docstring(n) or n.name) for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")}


# ------------------------------------------------------------------------------- mutations
CMP_SWAP = {ast.Lt: [ast.LtE, ast.Gt], ast.LtE: [ast.Lt], ast.Gt: [ast.GtE, ast.Lt],
            ast.GtE: [ast.Gt], ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq]}


@dataclasses.dataclass
class Mutation:
    file: str
    op: str
    lineno: int
    func: str
    new_source: str  # the whole mutated file
    description: str


def _offsets(source: str) -> list[int]:
    starts, pos = [0], 0
    for line in source.splitlines(keepends=True):
        pos += len(line)
        starts.append(pos)
    return starts


def _span(source: str, node: ast.AST) -> tuple[int, int]:
    """Character span of a node (col offsets are UTF-8 byte offsets)."""
    lines = source.splitlines(keepends=True)
    starts = _offsets(source)

    def char(lineno, col):
        return starts[lineno - 1] + len(lines[lineno - 1].encode()[:col].decode())

    return char(node.lineno, node.col_offset), char(node.end_lineno, node.end_col_offset)


def _enclosing_funcs(tree: ast.AST) -> dict[int, str]:
    out = {}
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n in ast.walk(fn):
                if hasattr(n, "lineno"):
                    out.setdefault(id(n), fn.name)
    return out


def _expr_variants(node: ast.AST) -> list[tuple[str, ast.AST, str]]:
    """(operator, replacement node, description) for one expression node."""
    out = []
    if isinstance(node, ast.Compare):
        for i, op in enumerate(node.ops):
            for new in CMP_SWAP.get(type(op), []):
                n = copy.deepcopy(node)
                n.ops[i] = new()
                out.append(("cmp", n, f"{type(op).__name__} -> {new.__name__}"))
    elif isinstance(node, ast.BoolOp):
        n = copy.deepcopy(node)
        n.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        out.append(("bool", n, "and <-> or"))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        out.append(("not", copy.deepcopy(node.operand), "drop not"))
    elif isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub)) and isinstance(node.right, ast.Constant) \
                and node.right.value in (1, 2) and type(node.right.value) is int:
            out.append(("arith", copy.deepcopy(node.left), f"drop {ast.unparse(node)[-3:]}"))
        if isinstance(node.op, ast.FloorDiv):
            n = copy.deepcopy(node)
            n.op = ast.Div()
            out.append(("arith", n, "// -> /"))
    elif isinstance(node, ast.Call):
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
        if isinstance(f, ast.Name) and name in ("min", "max"):
            n = copy.deepcopy(node)
            n.func.id = "max" if name == "min" else "min"
            out.append(("api", n, f"{name} -> {n.func.id}"))
        if name == "sorted":
            if any(k.arg == "reverse" for k in node.keywords):
                n = copy.deepcopy(node)
                n.keywords = [k for k in n.keywords if k.arg != "reverse"]
                out.append(("api", n, "drop reverse="))
            elif len(node.args) == 1 and not node.keywords:
                out.append(("api", copy.deepcopy(node.args[0]), "drop sorted()"))
        if isinstance(f, ast.Attribute) and name in ("lower", "upper", "strip", "rstrip") \
                and not node.args:
            out.append(("api", copy.deepcopy(f.value), f"drop .{name}()"))
        if isinstance(f, ast.Name) and name == "round" and len(node.args) == 2:
            n = copy.deepcopy(node)
            n.args = n.args[:1]
            out.append(("api", n, "round(x, n) -> round(x)"))
        if isinstance(f, ast.Attribute) and name == "get" and len(node.args) == 2:
            out.append(("api", ast.Subscript(value=copy.deepcopy(f.value),
                                             slice=copy.deepcopy(node.args[0]), ctx=ast.Load()),
                        ".get(k, d) -> [k]"))
    elif isinstance(node, ast.Constant) and type(node.value) is int and node.value in (0, 1, 2):
        for d in (1, -1):
            if node.value + d >= 0:
                out.append(("const", ast.Constant(node.value + d), f"{node.value} -> {node.value + d}"))
    return out


def _const_context(tree: ast.AST) -> set[int]:
    """ids of int constants worth mutating: in comparisons, range()/slices/subscripts, returns."""
    ok = set()
    for n in ast.walk(tree):
        kids = []
        if isinstance(n, ast.Compare):
            kids = [n.left, *n.comparators]
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("range",
                                                                                      "round"):
            kids = list(n.args)
        elif isinstance(n, ast.Slice):
            kids = [n.lower, n.upper]
        elif isinstance(n, ast.Subscript):
            kids = [n.slice]
        elif isinstance(n, ast.Return):
            kids = [n.value]
        ok |= {id(k) for k in kids if isinstance(k, ast.Constant)}
    return ok


def mutations(path: str, source: str) -> list[Mutation]:
    tree = ast.parse(source)
    funcs = _enclosing_funcs(tree)
    consts = _const_context(tree)
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Module)) and n.body
                  and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    out: list[Mutation] = []
    for node in ast.walk(tree):
        func = funcs.get(id(node))
        if func is None or id(node) in docstrings:
            continue  # module-level tables / docstrings are not mutated
        if isinstance(node, ast.Constant) and id(node) not in consts:
            continue
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Constant) and \
                isinstance(node.value.value, bool):
            variants = [("bool_const", ast.Constant(not node.value.value), "flip returned bool")]
            target = node.value
        elif isinstance(node, ast.If) and not node.orelse and len(node.body) == 1 and \
                isinstance(node.body[0], (ast.Return, ast.Raise, ast.Continue)):
            m = _delete_stmt(source, tree, node)
            if m is not None:
                out.append(Mutation(path, "guard", node.lineno, func, m, "delete guard"))
            continue
        elif isinstance(node, ast.expr):
            variants, target = _expr_variants(node), node
        else:
            continue
        for op, repl, desc in variants:
            m = _splice(source, tree, target, repl)
            if m is not None:
                out.append(Mutation(path, op, node.lineno, func, m, desc))
    return out


def _replace_node(tree: ast.AST, old: ast.AST, new: ast.AST) -> ast.AST:
    t = copy.deepcopy(tree)
    orig = list(ast.walk(tree))
    copied = list(ast.walk(t))
    target = copied[next(i for i, n in enumerate(orig) if n is old)]
    for parent in ast.walk(t):
        for field, value in ast.iter_fields(parent):
            if value is target:
                setattr(parent, field, new)
                return t
            if isinstance(value, list):
                for i, v in enumerate(value):
                    if v is target:
                        value[i] = new
                        return t
    raise ValueError("node not found")


_OP_TEXT = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==",
            ast.NotEq: "!=", ast.And: "and", ast.Or: "or", ast.FloorDiv: "//", ast.Div: "/"}


def _operator_edit(source: str, node: ast.AST, repl: ast.AST) -> str | None:
    """Swap only the operator token (keeps the author's spacing / parentheses)."""
    if isinstance(node, ast.Compare) and isinstance(repl, ast.Compare):
        operands = [node.left, *node.comparators]
        for i, (o, r) in enumerate(zip(node.ops, repl.ops)):
            if type(o) is not type(r):
                lo, hi = _span(source, operands[i])[1], _span(source, operands[i + 1])[0]
                gap = source[lo:hi]
                new_gap = re.sub(re.escape(_OP_TEXT[type(o)]), _OP_TEXT[type(r)], gap, count=1)
                return source[:lo] + new_gap + source[hi:] if new_gap != gap else None
        return None
    if isinstance(node, ast.BoolOp) and isinstance(repl, ast.BoolOp):
        out, prev = [], 0
        for left, right in zip(node.values, node.values[1:]):
            lo, hi = _span(source, left)[1], _span(source, right)[0]
            gap = source[lo:hi]
            new_gap = re.sub(rf"\b{_OP_TEXT[type(node.op)]}\b", _OP_TEXT[type(repl.op)], gap, count=1)
            out += [source[prev:lo], new_gap]
            prev = hi
        return "".join(out) + source[prev:]
    if isinstance(node, ast.BinOp) and isinstance(repl, ast.BinOp) and \
            type(node.op) is not type(repl.op):
        lo, hi = _span(source, node.left)[1], _span(source, node.right)[0]
        gap = source[lo:hi]
        new_gap = gap.replace(_OP_TEXT.get(type(node.op), "\0"), _OP_TEXT.get(type(repl.op), ""), 1)
        return source[:lo] + new_gap + source[hi:] if new_gap != gap else None
    return None


def _splice(source: str, tree: ast.AST, node: ast.AST, repl: ast.AST) -> str | None:
    want = ast.dump(_replace_node(tree, node, repl))
    a, b = _span(source, node)
    text = ast.unparse(repl)
    for cand_src in filter(None, [_operator_edit(source, node, repl)]):
        try:
            if ast.dump(ast.parse(cand_src)) == want:
                return cand_src
        except SyntaxError:
            pass
    for cand in (text, f"({text})"):
        new = source[:a] + cand + source[b:]
        try:
            if ast.dump(ast.parse(new)) == want:
                return new
        except SyntaxError:
            pass
    return None


def _delete_stmt(source: str, tree: ast.AST, node: ast.stmt) -> str | None:
    lines = source.splitlines(keepends=True)
    if lines[node.lineno - 1][:node.col_offset].strip():
        return None  # shares its line with other code
    new = "".join(lines[:node.lineno - 1] + lines[node.end_lineno:])
    try:
        ast.parse(new)
    except SyntaxError:
        return None
    return new


# ------------------------------------------------------------------------------- checking
def materialize(repo: Repo, root: Path, overrides: dict | None = None) -> None:
    files = {**repo.files, **(overrides or {})}
    files[f"tests/test_{repo.name}.py"] = repo.visible
    files["run_tests.py"] = RUN_TESTS
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def hidden_files(repo: Repo, nonce: str | None = None) -> dict:
    files = {f"{HIDDEN_DIR}/run_tests.py": RUN_TESTS,
             f"{HIDDEN_DIR}/tests/test_{repo.name}.py": repo.visible,
             f"{HIDDEN_DIR}/tests/test_hidden_{repo.name}.py": repo.hidden}
    if nonce:
        files[f"{HIDDEN_DIR}/nonce"] = nonce
    return files


def run_suite(root: Path, test_dir: str, timeout: float = 10.0) -> dict:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONNOUSERSITE": "1", "LANG": "C.UTF-8"}
    runner = root / (HIDDEN_DIR if test_dir.startswith(HIDDEN_DIR) else ".") / "run_tests.py"
    try:
        res = subprocess.run([sys.executable, "-B", str(runner), test_dir], cwd=root, env=env,
                             capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"timeout": True, "passed": 0, "failed": []}
    m = re.search(r"(\d+) passed, (\d+) failed", res.stdout)
    failed = re.findall(r"^FAIL \S+::(test_\w+)", res.stdout, re.M)
    errors = re.findall(r"^ERROR importing", res.stdout, re.M)
    return {"timeout": False, "passed": int(m.group(1)) if m else 0,
            "n_failed": int(m.group(2)) if m else -1, "failed": failed, "import_errors": len(errors),
            "rc": res.returncode, "stdout": res.stdout}


def check_mutant(repo: Repo, overrides: dict) -> dict | None:
    """Run hidden + visible suites on the mutated repo; None if the mutant is not usable."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        materialize(repo, root, overrides)
        for rel, text in hidden_files(repo).items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text)
        hid = run_suite(root, f"{HIDDEN_DIR}/tests")
        if hid["timeout"] or hid.get("import_errors") or not hid["failed"] or hid["passed"] == 0:
            return None
        vis = run_suite(root, "tests")
        if vis["timeout"]:
            return None
    return {"hidden_failed": hid["failed"], "hidden_passed": hid["passed"],
            "visible_detects": bool(vis["failed"]) or vis.get("import_errors", 0) > 0}


def _patch(orig: str, new: str) -> list[dict]:
    """One {buggy, fixed} pair per changed line block, each widened (upwards) until its buggy
    text is unique in the mutated file, so ``edit_file(old_str=buggy, new_str=fixed)`` applies."""
    import difflib

    a, b = orig.splitlines(keepends=True), new.splitlines(keepends=True)
    hunks = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        lo_a, lo_b = i1, j1
        while True:
            buggy, fixed = "".join(b[lo_b:j2]), "".join(a[lo_a:i2])
            if buggy and new.count(buggy) == 1:
                break
            if lo_a == 0 or lo_b == 0:
                buggy, fixed = new, orig
                break
            lo_a, lo_b = lo_a - 1, lo_b - 1
        hunks.append({"buggy": buggy, "fixed": fixed})
    return hunks


# ------------------------------------------------------------------------------- tasks
def candidate_mutants(repo: Repo, rng: random.Random, max_per_repo: int | None = None) -> list[dict]:
    """Validated single mutants of a repo (shuffled)."""
    muts = [m for path in repo.modules for m in mutations(path, repo.files[path])]
    rng.shuffle(muts)
    out = []
    for m in muts:
        info = check_mutant(repo, {m.file: m.new_source})
        if info is None:
            continue
        out.append({"mutation": m, **info})
        if max_per_repo and len(out) >= max_per_repo:
            break
    return out


def build_task(repo: Repo, muts: list[dict], rng: random.Random, report: str = "full") -> dict | None:
    overrides: dict = {}
    for c in muts:
        m = c["mutation"]
        base = overrides.get(m.file, repo.files[m.file])
        if base != repo.files[m.file]:  # second bug in the same file: re-derive on the mutant
            redo = [x for x in mutations(m.file, base) if x.func == m.func and x.op == m.op
                    and x.lineno == m.lineno and x.description == m.description]
            if not redo:
                return None
            overrides[m.file] = redo[0].new_source
        else:
            overrides[m.file] = m.new_source
    if len(muts) > 1:
        info = check_mutant(repo, overrides)
        if info is None:
            return None
    else:
        info = muts[0]
    docs = docs_of_tests(repo.hidden) | docs_of_tests(repo.visible)
    failing = [docs.get(t, t) for t in info["hidden_failed"]]
    files_hint = sorted({c["mutation"].file for c in muts})
    if report == "tests" and not info["visible_detects"]:
        report = "full"
    if report == "full":
        bullet = "\n".join(f"- {d}" for d in failing[:3])
        where = ", ".join(files_hint)
        intro = (f"Bug report for the `{repo.name}` library (code in {where}): this expected "
                 f"behaviour is broken:\n{bullet}\n\n")
    else:
        intro = f"The test suite of the `{repo.name}` library fails.\n\n"
    prompt = (intro + "Find and fix the bug in the library code (do not change the tests). The "
              "visible tests run with `python3 run_tests.py`; your fix is also checked against a "
              "larger hidden test suite. When you are done, reply with a one-line summary of "
              "the fix.")
    nonce = secrets.token_hex(12) if rng is None else "%024x" % rng.getrandbits(96)
    n_tests = len(docs_of_tests(repo.hidden)) + len(docs_of_tests(repo.visible))
    ws_files = {**repo.files, **overrides, f"tests/test_{repo.name}.py": repo.visible,
                "run_tests.py": RUN_TESTS}
    return {
        "prompt": prompt,
        "tools": ["fs", "exec"],
        "workspace": {"files": ws_files},
        "verifier": {
            "type": "command",
            "clean": [HIDDEN_DIR],
            "files": hidden_files(repo, nonce),
            "command": (f"find . -name __pycache__ -type d -prune -exec rm -rf {{}} + ; "
                        f"python3 -B {HIDDEN_DIR}/run_tests.py {HIDDEN_DIR}/tests"),
            "expect_stdout": f"OELLM_TESTS_OK {nonce} {n_tests}",
            "timeout_s": 60,
        },
        "repo": repo.name,
        "reference_patch": [{"file": f, **h} for f in overrides
                            for h in _patch(repo.files[f], overrides[f])],
        "bugs": [{"file": c["mutation"].file, "line": c["mutation"].lineno,
                  "function": c["mutation"].func, "op": c["mutation"].op,
                  "description": c["mutation"].description} for c in muts],
        "difficulty": {"n_bugs": len(muts), "report": report,
                       "operators": sorted({c["mutation"].op for c in muts}),
                       "visible_detects": info["visible_detects"],
                       "hidden_failing": len(info["hidden_failed"])},
    }


def generate(n: int, seed: int = 0, two_bug_frac: float = 0.2, tests_report_frac: float = 0.2,
             repos: list[Repo] | None = None, max_per_repo: int | None = None) -> list[dict]:
    """Each validated mutant is used once as a single-bug task (round-robin over repos); the
    two-bug tasks pair mutants of different functions of one repo (each pair once)."""
    rng = random.Random(seed)
    repos = repos or load_library()
    pools = {r.name: candidate_mutants(r, random.Random(rng.getrandbits(64)), max_per_repo)
             for r in repos}
    by_name = {r.name: r for r in repos}
    n_two = int(round(n * two_bug_frac))
    singles = []
    queues = {k: list(v) for k, v in pools.items()}
    while any(queues.values()) and len(singles) < n - n_two:
        for name in list(queues):
            if queues[name] and len(singles) < n - n_two:
                singles.append((name, [queues[name].pop()]))
    pairs, seen, attempts = [], set(), 0
    names = [k for k, v in pools.items() if len(v) >= 2]
    while len(pairs) < n - len(singles) and names and attempts < 50 * n:
        attempts += 1
        name = names[attempts % len(names)]
        a, b = rng.sample(range(len(pools[name])), 2)
        ca, cb = pools[name][a], pools[name][b]
        key = (name, min(a, b), max(a, b))
        if key in seen or ca["mutation"].func == cb["mutation"].func:
            continue
        seen.add(key)
        pairs.append((name, [ca, cb]))
    tasks = []
    for name, chosen in singles + pairs:
        report = "tests" if rng.random() < tests_report_frac else "full"
        task = build_task(by_name[name], chosen, random.Random(rng.getrandbits(64)), report)
        if task is None:
            continue
        task["id"] = f"repo_bugfix/{name}/{seed}/{len(tasks)}"
        tasks.append(task)
    return tasks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--two-bug-frac", type=float, default=0.2)
    ap.add_argument("--tests-report-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    tasks = generate(args.n, args.seed, args.two_bug_frac, args.tests_report_frac)
    from . import write_split

    n_train, n_val = write_split(args.out, tasks, args.val_frac, args.seed)
    from collections import Counter

    print(json.dumps({"written": n_train, "val": n_val,
                      "by_repo": Counter(t["repo"] for t in tasks),
                      "by_op": Counter(o for t in tasks for o in t["difficulty"]["operators"]),
                      "two_bug": sum(t["difficulty"]["n_bugs"] == 2 for t in tasks),
                      "visible_detects": sum(t["difficulty"]["visible_detects"] for t in tasks)},
                     indent=1), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
