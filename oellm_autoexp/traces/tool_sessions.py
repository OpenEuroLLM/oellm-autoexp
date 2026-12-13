"""Multi-segment ("session") tasks built from our RL environments, shared by generator 2 (env_followups.py: the
teacher inside rl.EpisodeRunner with our tools) and generator 3 (pi_harness.py: the teacher inside the pi coding
agent). A session is one workspace and a sequence of user requests; each request after the first is a follow-up
in the same conversation and workspace, and each has its own verifier (tool_traces.md §3)::

    {"id", "family", "tools": ["fs", "exec"] | ["web"], "workspace": {"files": {...}},
     "segments": [{"prompt", "verifier": rl.rewards spec | null, "must_keep": [...], "cleanup": [...]}],
     "meta": {...}}

Families (all verifiable without an LLM judge):

* ``data_multi``    data_analysis: one messy dataset, 2-3 different questions in turn (each answer checked by the
                    env's numeric / short_answer verifier; the reference solver must agree on every question)
* ``repo_fix_test`` repo_bugfix: fix a bug (hidden suite + nonce), then "add a regression test": the test must pass
                    on the fixed code and FAIL on the original buggy code (checked in temp copies, own nonce)
* ``repo_two_bug``  repo_bugfix: two bugs in one repo reported one after the other (final check: hidden suite)
* ``fs_chain``      synth_fs: 2-3 file-system tasks with disjoint files in one workspace
* ``web_chain``     web_multihop: two questions answered with the offline web (needs the web store)

``cleanup`` paths are removed from the workspace after a segment's verification (the command verifiers copy hidden
tests into ``.oellm_hidden``; the next request must not see them).
"""

from __future__ import annotations

import json
import random
import secrets
from typing import Any, Sequence

FOLLOW = ["Thanks! Next question about the same data: ", "Great. One more thing, same files: ",
          "Ok. Now I also need this: ", "Next: ", "Perfect, thank you. Another one: ", "Good. Follow-up: "]


def _follow(rng: random.Random, text: str) -> str:
    return rng.choice(FOLLOW) + text


# ------------------------------------------------------------------------------------------------ data analysis

def data_multi(rng: random.Random, n_questions: int = 3) -> dict | None:
    from oellm_autoexp.rl.envs import data_analysis as da
    from oellm_autoexp.rl.rewards import env_answers

    fam = rng.choice(sorted(da.FAMILIES))
    gen, ask, _ = da.FAMILIES[fam]
    rows, mess = rng.choice([40, 200, 1000]), rng.choice([0, 1, 2])
    files, data = gen(rng, rows, mess)
    segs, kinds = [], set()
    for _ in range(12):
        if len(segs) >= n_questions:
            break
        q = ask(rng, data)
        if q is None:
            continue
        question, spec, ans = q
        if spec["kind"] in kinds:
            continue
        v = da._verifier(ans)
        if v is None:
            continue
        verifier, answer = v
        got = da.run_solver(fam, files, spec)
        fn = env_answers.numeric_reward if verifier["type"] == "numeric" else env_answers.short_answer_reward
        if fn(f"<answer>{got}</answer>", verifier)[0] != 1.0:
            continue
        kinds.add(spec["kind"])
        segs.append({"question": question, "verifier": verifier, "answer": answer, "spec": spec})
    if len(segs) < 2:
        return None
    names = ", ".join(sorted(n for n in files if n != "README.md"))
    first = (f"The workspace contains {names} and a README.md that explains the data and how to treat messy values. "
             f"{segs[0]['question']}\n\nUse the tools to inspect the files and compute the answer (Python 3 is "
             f"available). Give only the final answer inside <answer></answer> tags.")
    out = [{"prompt": first, "verifier": segs[0]["verifier"], "must_keep": []}]
    for s in segs[1:]:
        out.append({"prompt": _follow(rng, s["question"] + " Again, put only the final answer inside "
                                      "<answer></answer> tags."), "verifier": s["verifier"],
                    "must_keep": ["<answer></answer>"]})
    return {"family": "data_multi", "tools": ["fs", "exec"], "workspace": {"files": files}, "segments": out,
            "meta": {"data_family": fam, "rows": rows, "mess": mess,
                     "answers": [s["answer"] for s in segs], "kinds": [s["spec"]["kind"] for s in segs]}}


# ------------------------------------------------------------------------------------------------ repo bug-fix

CHECK_REGRESSION = r'''"""Regression-test check: tests/test_regression.py passes on the workspace (fixed) and fails on the
original buggy sources (temp copies; the buggy sources are in bug.json)."""
import json, os, re, shutil, subprocess, sys, tempfile
H = ".oellm_hidden"
nonce = open(os.path.join(H, "reg_nonce")).read().strip()
os.remove(os.path.join(H, "reg_nonce"))
bug = json.load(open(os.path.join(H, "bug.json")))
REG = os.path.join("tests", "test_regression.py")
if not os.path.exists(REG):
    print("no tests/test_regression.py"); sys.exit(1)
src = open(REG).read()
if not re.search(r"^def test_\w+", src, re.M):
    print("no test_ function in tests/test_regression.py"); sys.exit(1)

def copy(buggy):
    root = tempfile.mkdtemp(dir=H)
    for item in os.listdir("."):
        if item in (H, "tests") or item.startswith(".") or item == "__pycache__":
            continue
        s = os.path.join(".", item)
        (shutil.copytree if os.path.isdir(s) else shutil.copy)(s, os.path.join(root, item))
    os.makedirs(os.path.join(root, "regtests"))
    shutil.copy(REG, os.path.join(root, "regtests", "test_regression.py"))
    shutil.copy(os.path.join(H, "run_tests.py"), os.path.join(root, "run_tests.py"))
    if buggy:
        for rel, text in bug.items():
            with open(os.path.join(root, rel), "w") as fh:
                fh.write(text)
    return root

def run(root):
    r = subprocess.run([sys.executable, "-B", "run_tests.py", "regtests"], cwd=root, capture_output=True,
                       text=True, timeout=30)
    return r.returncode, r.stdout

rc_fix, out_fix = run(copy(False))
rc_bug, out_bug = run(copy(True))
print("fixed:", out_fix.strip().splitlines()[-1:] , "buggy:", out_bug.strip().splitlines()[-1:])
if rc_fix != 0:
    print("regression test fails on the fixed code"); sys.exit(1)
if rc_bug == 0 or "ERROR importing" in out_bug or not re.search(r"^FAIL ", out_bug, re.M):
    print("regression test does not fail on the buggy code"); sys.exit(1)
print("OELLM_REG_OK " + nonce)
'''


def _repo_pools(rng: random.Random, cache: dict) -> tuple[list, dict]:
    from oellm_autoexp.rl.envs import repo_bugfix as rb

    if "pools" not in cache:
        repos = rb.load_library()
        cache["repos"] = {r.name: r for r in repos}
        cache["pools"] = {r.name: rb.candidate_mutants(r, random.Random(rng.getrandbits(64))) for r in repos}
    return cache["repos"], cache["pools"]


def repo_fix_test(rng: random.Random, cache: dict) -> dict | None:
    from oellm_autoexp.rl.envs import repo_bugfix as rb

    repos, pools = _repo_pools(rng, cache)
    name = rng.choice([k for k, v in pools.items() if v])
    cand = rng.choice(pools[name])
    task = rb.build_task(repos[name], [cand], random.Random(rng.getrandbits(64)), "full")
    if task is None:
        return None
    m = cand["mutation"]
    nonce = "%024x" % rng.getrandbits(96)
    files = {**rb.hidden_files(repos[name]), f"{rb.HIDDEN_DIR}/check_regression.py": CHECK_REGRESSION,
             f"{rb.HIDDEN_DIR}/bug.json": json.dumps({m.file: m.new_source}), f"{rb.HIDDEN_DIR}/reg_nonce": nonce}
    ver2 = {"type": "command", "clean": [rb.HIDDEN_DIR], "files": files,
            "command": (f"find . -name __pycache__ -type d -prune -exec rm -rf {{}} + ; "
                        f"python3 -B {rb.HIDDEN_DIR}/run_tests.py {rb.HIDDEN_DIR}/tests && "
                        f"python3 -B {rb.HIDDEN_DIR}/check_regression.py"),
            "expect_stdout": f"OELLM_REG_OK {nonce}", "timeout_s": 120}
    p2 = rng.choice([
        "Thanks! Please also add a regression test for this bug in tests/test_regression.py: a test_ function that "
        "passes with your fix and would have failed before it. Run it with `python3 run_tests.py` to check.",
        "Nice. Can you add a test in tests/test_regression.py that would have caught this bug (it should fail on "
        "the old code and pass now)? Make sure `python3 run_tests.py` passes.",
    ])
    return {"family": "repo_fix_test", "tools": task["tools"], "workspace": task["workspace"],
            "segments": [{"prompt": task["prompt"], "verifier": task["verifier"], "cleanup": [rb.HIDDEN_DIR]},
                         {"prompt": p2, "verifier": ver2, "must_keep": ["tests/test_regression.py"],
                          "cleanup": [rb.HIDDEN_DIR]}],
            "meta": {"repo": name, "bugs": task["bugs"], "reference_patch": task["reference_patch"]}}


def repo_two_bug(rng: random.Random, cache: dict) -> dict | None:
    from oellm_autoexp.rl.envs import repo_bugfix as rb

    repos, pools = _repo_pools(rng, cache)
    name = rng.choice([k for k, v in pools.items() if len(v) >= 2])
    for _ in range(20):
        ca, cb = rng.sample(pools[name], 2)
        if ca["mutation"].func != cb["mutation"].func:
            break
    else:
        return None
    task = rb.build_task(repos[name], [ca, cb], random.Random(rng.getrandbits(64)), "full")
    if task is None:
        return None
    docs = rb.docs_of_tests(repos[name].hidden) | rb.docs_of_tests(repos[name].visible)
    rep = lambda c: "\n".join(f"- {docs.get(t, t)}" for t in c["hidden_failed"][:3])  # noqa: E731
    p1 = (f"Bug report for the `{name}` library (code in {ca['mutation'].file}): this expected behaviour is "
          f"broken:\n{rep(ca)}\n\nFind and fix the bug in the library code (do not change the tests). The visible "
          f"tests run with `python3 run_tests.py`. Reply with a one-line summary of the fix.")
    p2 = (f"Thanks. Another report came in for `{name}` (code in {cb['mutation'].file}):\n{rep(cb)}\n\nPlease fix "
          f"this one as well, without breaking the first fix.")
    return {"family": "repo_two_bug", "tools": task["tools"], "workspace": task["workspace"],
            "segments": [{"prompt": p1, "verifier": None},
                         {"prompt": p2, "verifier": task["verifier"], "must_keep": [cb["mutation"].file],
                          "cleanup": [rb.HIDDEN_DIR]}],
            "meta": {"repo": name, "bugs": task["bugs"], "reference_patch": task["reference_patch"]}}


# ------------------------------------------------------------------------------------------------ synth fs / web

def fs_chain(rng: random.Random, n: int = 3) -> dict | None:
    from oellm_autoexp.rl import synth_fs

    tasks = synth_fs.generate(12, seed=rng.getrandbits(31))
    rng.shuffle(tasks)
    chosen, used = [], set()
    for t in tasks:
        paths = set(t["workspace"]["files"]) | set((t["verifier"].get("files") or {})) | \
            set(t["verifier"].get("absent") or [])
        tops = {p.split("/")[0] for p in paths}
        if tops & used or t["family"] in {c["family"] for c in chosen}:
            continue
        used |= tops
        chosen.append(t)
        if len(chosen) >= n:
            break
    if len(chosen) < 2:
        return None
    files: dict = {}
    for t in chosen:
        files.update(t["workspace"]["files"])
    segs = [{"prompt": chosen[0]["prompt"], "verifier": chosen[0]["verifier"]}]
    segs += [{"prompt": _follow(rng, t["prompt"]), "verifier": t["verifier"], "must_keep": []} for t in chosen[1:]]
    # fs + exec always: synth_fs's move tasks require deleting the source (no fs tool deletes; bash does)
    tools = sorted({x for t in chosen for x in t.get("tools", ["fs"])} | {"fs", "exec"})
    return {"family": "fs_chain", "tools": tools, "workspace": {"files": files}, "segments": segs,
            "meta": {"families": [t["family"] for t in chosen]}}


def web_chain(rng: random.Random, web_tasks: Sequence[dict]) -> dict | None:
    if len(web_tasks) < 2:
        return None
    a, b = rng.sample(list(web_tasks), 2)
    return {"family": "web_chain", "tools": ["web"], "workspace": {"files": {}},
            "segments": [{"prompt": a["prompt"], "verifier": a["verifier"]},
                         {"prompt": _follow(rng, b["prompt"]), "verifier": b["verifier"], "must_keep": []}],
            "meta": {"tasks": [a.get("id"), b.get("id")]}}


BUILDERS = {"data_multi": data_multi, "repo_fix_test": repo_fix_test, "repo_two_bug": repo_two_bug,
            "fs_chain": fs_chain, "web_chain": web_chain}


def make_sessions(n: int, seed: int = 0, families: dict[str, float] | None = None,
                  web_tasks: Sequence[dict] | None = None) -> list[dict]:
    """n sessions; ``families`` = weights (default: data 0.3, repo_fix_test 0.25, repo_two_bug 0.15, fs 0.3)."""
    rng = random.Random(seed)
    fams = dict(families or {"data_multi": 0.3, "repo_fix_test": 0.25, "repo_two_bug": 0.15, "fs_chain": 0.3})
    if not web_tasks:
        fams.pop("web_chain", None)
    names, w = list(fams), list(fams.values())
    cache: dict = {}
    out, attempts = [], 0
    while len(out) < n and attempts < 20 * n:
        attempts += 1
        fam = rng.choices(names, w)[0]
        sub = random.Random(rng.getrandbits(64))
        if fam in ("repo_fix_test", "repo_two_bug"):
            s = BUILDERS[fam](sub, cache)
        elif fam == "web_chain":
            s = web_chain(sub, web_tasks or [])
        else:
            s = BUILDERS[fam](sub)
        if s is None:
            continue
        s["id"] = f"session/{fam}/{seed}/{len(out)}"
        out.append(s)
    return out


def new_nonce() -> str:
    return secrets.token_hex(12)


__all__ = ["make_sessions", "BUILDERS", "CHECK_REGRESSION"]
_ = Any
