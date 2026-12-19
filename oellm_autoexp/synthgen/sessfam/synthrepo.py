"""Family 2: synthetic repositories (session_families.md §3.2).

Design (teacher, thinking): a small Python package from the facets (domain x architecture x size x code style) with
visible tests, a hidden test suite (docstrings = expected behaviour), a feature request (message + reference
implementation + hidden feature tests) and, for ``bug: semantic``, a buggy version of one module + the user's bug
report. Tests use the repo_bugfix runner (plain ``test_*`` functions, no pytest).

Validation (sandbox): the base passes visible + hidden; the feature tests fail on the base and pass with the
reference; the bug (semantic, else an AST mutant of rl/envs/repo_bugfix.py's operators) fails >= 1 hidden test
without import errors.

Session (fs + exec): 1. the bug report (verifier: hidden suite + nonce), [2. a regression test that fails on the
buggy code (tool_sessions.CHECK_REGRESSION)], 3. the feature request (verifier: hidden suite + feature tests +
nonce). Hidden files are removed after each verification.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from typing import Mapping

from oellm_autoexp.traces.schema import stable_hash

from .common import (Heldout, drop_record, exec_files, finish, parse_files, parse_tag, pick, safe_relpath,
                     solve_session, usage_tool_format, SYSTEM_VARIANTS)

GEN = "sess_repo"

DESIGN = """You write a small, realistic Python project for a coding exercise. An AI assistant will later work \
in this repository: fix a reported bug and then implement a feature request.

Facets:
- Domain / topic: {domain} / {topic}
- Architecture: {architecture}
- Size: {size}
- Code style: {style}
- Feature to request later: {feature}
- The person who maintains it: {persona}

Write these parts (Python 3 standard library only):

1. The package, one <file name="PKG/module.py">...</file> per file, where PKG is a short, specific lowercase package
   name for this project (not a standard-library module name), including PKG/__init__.py with a docstring and the
   public API. Real, working, idiomatic code with some non-trivial logic (edge cases, validation, small algorithms).
2. <file name="README.md">: what the project does and how to run the tests: `python3 run_tests.py`.
3. <file name="tests/test_PKG.py">: 4-8 visible tests.
4. <file name="hidden/test_hidden.py">: at least {min_hidden} more tests that cover the behaviour thoroughly
   (including edge cases). Every test function has a one-line docstring that states the expected behaviour in plain
   words (e.g. "parse_duration('1h30m') returns 5400 seconds").
   Tests are plain functions named test_* using assert (no pytest, no fixtures); they import from PKG.
5. <feature_request>the maintainer's message asking for the feature</feature_request>: written in the maintainer's
   voice; it must state the exact public interface (names, parameters, return values, errors) so that it can be
   tested, but not how to implement it.
6. The reference implementation of the feature: the complete new version of every file it changes, as
   <file name="feature/PKG/module.py">...</file> (same relative path under feature/).
7. <file name="feature/test_feature.py">: 3-6 tests of the new feature (same style, with docstrings).
{bug_part}
Do not explain anything outside these blocks."""

BUG_PART = """8. A realistic, subtle bug: the complete buggy version of ONE package module as
   <file name="bug/PKG/module.py">...</file> (a logic mistake a developer could make, e.g. a wrong boundary, a
   missed case, a wrong default; the file must still import), and
   <bug_report>the user's message reporting the symptom they observed (what they did, what they expected, what
   happened), not the cause</bug_report>.
"""

REPORT_INTROS = [
    "Hi, I'm working with the `{pkg}` package and something seems off.",
    "Bug report for `{pkg}`:",
    "Hey -- quick one about `{pkg}`. I think there's a bug.",
    "We use `{pkg}` in production and noticed a problem.",
    "Something in `{pkg}` doesn't behave like the docs say.",
    "I ran into an issue with `{pkg}` today.",
]
REPORT_ENDS = [
    "Could you find and fix it in the library code? Please don't change the tests. The tests run with "
    "`python3 run_tests.py`.",
    "Please fix the bug (library code only, not the tests) and tell me briefly what was wrong. "
    "`python3 run_tests.py` runs the test suite.",
    "Can you track this down and fix it? Run `python3 run_tests.py` to check; leave the existing tests alone.",
]
REGRESSION = [
    "Thanks! Please also add a regression test for this bug in tests/test_regression.py: a test_ function that "
    "passes with your fix and would have failed before it. Run it with `python3 run_tests.py`.",
    "Great. Can you add a test in tests/test_regression.py that would have caught this bug (fails on the old code, "
    "passes now)? Make sure `python3 run_tests.py` passes.",
]
H = ".oellm_hidden"


def design_prompt(it: Mapping, min_hidden: int = 8) -> str:
    f = it["facets"]
    return DESIGN.format(domain=f["domain"], topic=f["topic"], architecture=f["architecture"], size=f["size"],
                         style=f["style"], feature=f["feature"], persona=f["persona"], min_hidden=min_hidden,
                         bug_part=BUG_PART if f["bug"] == "semantic" else "")


def parse_design(text: str, semantic: bool) -> tuple[dict | None, str]:
    files = parse_files(text)
    pkgs = {p.split("/", 1)[0] for p in files if p.endswith("/__init__.py") and p.count("/") == 1}
    if len(pkgs) != 1:
        return None, "design_invalid:package"
    pkg = pkgs.pop()
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,30}", pkg) or pkg in sys.stdlib_module_names or \
            pkg in ("tests", "hidden", "feature", "bug"):
        return None, "design_invalid:package_name"
    src = {p: t for p, t in files.items() if p.startswith(pkg + "/") and p.endswith(".py")}
    vis = files.get(f"tests/test_{pkg}.py") or next((t for p, t in files.items() if p.startswith("tests/test_")), None)
    hid = files.get("hidden/test_hidden.py")
    feat_tests = files.get("feature/test_feature.py")
    feat = {p[len("feature/"):]: t for p, t in files.items() if p.startswith(f"feature/{pkg}/") and p.endswith(".py")}
    req = parse_tag(text, "feature_request")
    if not (src and vis and hid and feat_tests and feat and req):
        return None, "design_invalid:parts"
    d = {"pkg": pkg, "src": src, "readme": files.get("README.md") or f"# {pkg}\n\nRun the tests: `python3 "
         "run_tests.py`\n", "visible": vis, "hidden": hid, "feature": feat, "feature_tests": feat_tests,
         "feature_request": req}
    if not all(safe_relpath(p) for p in [*src, *feat]):
        return None, "design_invalid:paths"
    if semantic:
        bug = {p[len("bug/"):]: t for p, t in files.items() if p.startswith(f"bug/{pkg}/") and p.endswith(".py")}
        rep = parse_tag(text, "bug_report")
        if len(bug) == 1 and rep and next(iter(bug)) in src and bug[next(iter(bug))] != src[next(iter(bug))]:
            d["bug"] = {"file": next(iter(bug)), "source": next(iter(bug.values())), "report": rep, "kind": "semantic"}
    if sum(len(t) for t in [*src.values(), vis, hid, feat_tests, *feat.values()]) > 250_000:
        return None, "design_invalid:size"
    return d, ""


def _suite(out: str) -> dict:
    """Counts of the runner's summary lines, in order: [{passed, failed, import_errors, failed_tests}]."""
    res = []
    for block in re.split(r"(?m)^=== SUITE .*$", out)[1:]:
        m = re.search(r"(\d+) passed, (\d+) failed", block)
        res.append({"passed": int(m.group(1)) if m else 0, "failed": int(m.group(2)) if m else -1,
                    "import_errors": len(re.findall(r"^ERROR importing", block, re.M)),
                    "failed_tests": re.findall(r"^FAIL \S+::(test_\w+)", block, re.M)})
    return res


def _script(suites: list[str]) -> str:
    return "; ".join(f"echo '=== SUITE {s}'; python3 -B run_tests.py {s}" for s in suites)


def base_files(d: Mapping, overrides: Mapping | None = None) -> dict:
    from oellm_autoexp.rl.envs.repo_bugfix import RUN_TESTS

    return {**d["src"], **dict(overrides or {}), "README.md": d["readme"], f"tests/test_{d['pkg']}.py": d["visible"],
            "run_tests.py": RUN_TESTS}


async def _run(files: Mapping, suites: list[str], sandbox_cfg, timeout: float = 60.0) -> list[dict]:
    r = await exec_files(files, _script(suites), sandbox_cfg=sandbox_cfg, timeout=timeout, snapshot=False)
    out = _suite(r.stdout)
    for o in out:
        o["tail"] = ""
    if out and any(o["failed"] for o in out):
        fails = [ln for ln in (r.stdout or "").splitlines() if ln.startswith(("FAIL ", "ERROR ", "  File", "    "))
                 or "Error" in ln]
        out[0]["tail"] = "\n".join(fails)[-1500:]
    return out if len(out) == len(suites) else [{"passed": 0, "failed": -1, "import_errors": 0,
                                                  "failed_tests": []}] * len(suites)


async def validate(d: dict, item: Mapping, *, sandbox_cfg, heldout: Heldout, max_mutants: int = 16,
                   min_hidden: int = 8) -> tuple[dict | None, str, dict]:
    from oellm_autoexp.rl.envs.repo_bugfix import mutations

    info: dict = {"pkg": d["pkg"], "modules": sorted(d["src"])}
    hid = {"hidden/test_hidden.py": d["hidden"]}
    feat = {"feat/test_feature.py": d["feature_tests"]}
    vis_r, hid_r, feat_base = await _run({**base_files(d), **hid, **feat}, ["tests", "hidden", "feat"], sandbox_cfg)
    info["base"] = {"visible": vis_r["passed"], "hidden": hid_r["passed"], "feature_on_base_failed": feat_base["failed"]}
    if vis_r["failed"] != 0 or hid_r["failed"] != 0 or vis_r["passed"] < 2:
        info["test_output"] = vis_r.get("tail", "")
        return None, "solution_failed:base_tests", info
    if hid_r["passed"] < min_hidden:
        return None, "few_cases", info
    if feat_base["failed"] == 0:
        return None, "trivial_feature", info
    v2, h2, f2 = await _run({**base_files(d, d["feature"]), **hid, **feat}, ["tests", "hidden", "feat"], sandbox_cfg)
    if v2["failed"] != 0 or h2["failed"] != 0 or f2["failed"] != 0 or f2["passed"] < 2:
        info["feature_ref"] = {"visible_failed": v2["failed"], "hidden_failed": h2["failed"],
                               "feature_failed": f2["failed"]}
        info["test_output"] = v2.get("tail", "")
        return None, "solution_failed:feature_reference", info
    # ---- the bug: the teacher's semantic bug, else an AST mutant
    bug = None
    cands = []
    if d.get("bug"):
        cands.append(d["bug"])
    rng = random.Random(stable_hash(item["id"], "mutants"))
    muts = [m for p in sorted(d["src"]) if not p.endswith("__init__.py") for m in mutations(p, d["src"][p])]
    rng.shuffle(muts)
    cands += [{"file": m.file, "source": m.new_source, "kind": "mutation", "op": m.op, "func": m.func,
               "line": m.lineno, "description": m.description} for m in muts[:max_mutants]]
    tried = 0
    for c in cands:
        tried += 1
        r, = await _run({**base_files(d, {c["file"]: c["source"]}), **hid}, ["hidden"], sandbox_cfg)
        if r["import_errors"] == 0 and r["failed"] >= 1 and r["passed"] >= 1:
            bug = {**c, "hidden_failed": r["failed_tests"]}
            break
    info["bug_tries"] = tried
    if bug is None:
        return None, "no_task:bug", info
    hits = heldout.hits(files={**d["src"], "v": d["visible"], "h": d["hidden"]},
                        prompts=[d["feature_request"], bug.get("report") or ""])
    if hits:
        info["heldout"] = hits[:5]
        return None, "hidden_heldout", info
    info.update(bug={k: bug[k] for k in ("file", "kind") if k in bug}, n_hidden=hid_r["passed"],
                n_visible=vis_r["passed"], n_feature=f2["passed"])
    return {"design": d, "bug": bug, "n_visible": vis_r["passed"], "n_hidden": hid_r["passed"],
            "n_feature": f2["passed"]}, "", info


def _cmd_verifier(files: dict, n_tests: int, nonce: str, extra: str = "") -> dict:
    return {"type": "command", "clean": [H], "files": {**files, f"{H}/nonce": nonce},
            "command": (f"find . -name __pycache__ -type d -prune -exec rm -rf {{}} + ; "
                        f"python3 -B {H}/run_tests.py {H}/tests{extra}"),
            "expect_stdout": f"OELLM_TESTS_OK {nonce} {n_tests}", "timeout_s": 120}


def build_session(item: Mapping, v: Mapping) -> dict:
    from oellm_autoexp.rl.envs.repo_bugfix import RUN_TESTS, docs_of_tests

    from oellm_autoexp.traces.tool_sessions import CHECK_REGRESSION

    d, bug, f = v["design"], v["bug"], item["facets"]
    pkg = d["pkg"]
    rng = random.Random(stable_hash(item["id"], "session"))
    nonce = lambda: "%024x" % rng.getrandbits(96)  # noqa: E731
    hidden_base = {f"{H}/run_tests.py": RUN_TESTS, f"{H}/tests/test_{pkg}.py": d["visible"],
                   f"{H}/tests/test_hidden_{pkg}.py": d["hidden"]}
    if bug["kind"] == "semantic":
        report = bug["report"].rstrip() + "\n\n" + rng.choice(REPORT_ENDS)
    else:
        docs = docs_of_tests(d["hidden"])
        bullets = "\n".join(f"- {docs.get(t, t)}" for t in bug["hidden_failed"][:3])
        report = (rng.choice(REPORT_INTROS).format(pkg=pkg) + f" This expected behaviour is broken:\n{bullets}\n\n"
                  + rng.choice(REPORT_ENDS))
    segs = [{"prompt": report, "verifier": _cmd_verifier(hidden_base, v["n_visible"] + v["n_hidden"], nonce()),
             "cleanup": [H]}]
    if f.get("third") == "regression_test":
        n2 = nonce()
        files = {**hidden_base, f"{H}/check_regression.py": CHECK_REGRESSION,
                 f"{H}/bug.json": json.dumps({bug["file"]: bug["source"]}), f"{H}/reg_nonce": n2}
        segs.append({"prompt": rng.choice(REGRESSION), "must_keep": ["tests/test_regression.py"], "cleanup": [H],
                     "verifier": {"type": "command", "clean": [H], "files": files,
                                  "command": (f"find . -name __pycache__ -type d -prune -exec rm -rf {{}} + ; "
                                              f"python3 -B {H}/run_tests.py {H}/tests && "
                                              f"python3 -B {H}/check_regression.py"),
                                  "expect_stdout": f"OELLM_REG_OK {n2}", "timeout_s": 120}})
    feat_files = {**hidden_base, f"{H}/tests/test_feature_{pkg}.py": d["feature_tests"]}
    segs.append({"prompt": d["feature_request"].rstrip() + "\n\nThe existing tests (`python3 run_tests.py`) must "
                 "keep passing.", "cleanup": [H],
                 "verifier": _cmd_verifier(feat_files, v["n_visible"] + v["n_hidden"] + v["n_feature"], nonce())})
    ws = {**base_files(d, {bug["file"]: bug["source"]})}
    return {"id": item["id"], "family": "synth_repo", "tools": ["fs", "exec"], "workspace": {"files": ws},
            "segments": segs, "meta": {"pkg": pkg, "bug": {k: bug.get(k) for k in ("file", "kind", "op", "func")}}}


async def run_item(item: Mapping, ctx, cfg) -> dict:
    from oellm_autoexp.traces.synth.common import Usage

    from .common import design_loop

    u = Usage()
    semantic = item["facets"].get("bug") == "semantic"
    heldout = Heldout.load(cfg.heldout)

    async def check(d):
        return await validate(d, item, sandbox_cfg=cfg.sandbox, heldout=heldout, max_mutants=cfg.max_mutants,
                              min_hidden=cfg.min_hidden_tests)

    d, v, why, info, _r = await design_loop(ctx, cfg, item, design_prompt(item, cfg.min_hidden_tests),
                                            lambda t: parse_design(t, semantic), check, u)
    if v is None:
        return drop_record(GEN, item, [why], usage_tool_format(u), validation=info)
    session = build_session(item, v)
    rec = await solve_session(session, ctx, gen=GEN, env=cfg.env, sandbox_cfg=cfg.sandbox,
                              client_config=cfg.client_config, system=pick(SYSTEM_VARIANTS, item["id"], "system"),
                              if_turns=getattr(cfg, "if_turns", None), plan_key=str(item["id"]),
                              lang=(item.get("facets") or {}).get("lang"))
    return finish(rec, item, usage_tool_format(u), validation=info, opening=session["segments"][0]["prompt"][:300],
                  files=sorted(d["src"]), n_segments=len(session["segments"]),
                  file_sha=sorted({hashlib.sha256(t.encode()).hexdigest()[:16] for t in d["src"].values()}))


__all__ = ["run_item", "design_prompt", "parse_design", "validate", "build_session", "GEN"]
