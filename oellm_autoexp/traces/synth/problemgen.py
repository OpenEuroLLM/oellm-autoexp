"""Problem synthesis: the teacher writes NEW problems (seeded by topics, skill lists or seed problems; "evolve":
harder variants, combinations, other domains) with answers that are verified, not trusted. They feed both the
chat data (the verified solutions are conversations) and the RL task pool (rl/tasks.py rows).

* ``math``: proposal JSON {"problem", "answer"} (thinking on); ``k`` independent solves (thinking on, fresh
  requests, no access to the proposal); kept when >= ``min_agree`` solves agree with the proposed answer
  (math_verifier equivalence). Difficulty = the teacher's own pass rate (agreeing solves / k): 1.0 = easy for
  the teacher. RL row: verifier {"type": "math", "answer"}.
* ``code``: proposal JSON {"problem" (stdin/stdout), "solution" (Python), "inputs" [>= 6 test inputs incl. edge
  cases], "examples" [{"input", "output"}] (the statement's examples)}. The expected outputs are COMPUTED by running
  the reference solution in our sandbox (rl/sandbox.py), never taken from the teacher. Kept when the solution runs
  on every input within the time limit, the teacher's example outputs equal the executed ones (statement and
  solution agree), outputs are not all identical, and trivial programs (print nothing / echo the input / print 0)
  fail. RL row: verifier {"type": "code", "mode": "io", "cases"} (rewards/code_tests.py).
* ``if``: the teacher writes a fresh task for a topic; 2-4 constraints (problems.CONSTRAINT_MAKERS) are attached;
  kept when a no-think teacher answer satisfies all of them (feasible). RL row: verifier ifeval.
* ``tool``: a data-analysis task for the fs + exec tool env (the rl_tasks/tool_envs/data_analysis format): the
  teacher writes a small messy dataset (CSV / JSON), a README with the cleaning rules, a question and a Python
  program that computes the answer; the program is RUN in the sandbox on the files; kept when it runs, prints one
  short answer, and the answer depends on the data (it changes under at least one of four record subsets).
  RL row: {"prompt", "tools": ["fs", "exec"], "workspace": {"files"}, "verifier": numeric / short_answer}.

Afterwards (synth_data.py ``decon`` / ``dedup``): decontamination against the eval references
(decontam.NgramIndex, streamed) and near-dedup against existing pools (dedup.py MinHash).
"""

from __future__ import annotations

import collections
import json
import random
from typing import Mapping, Sequence

from oellm_autoexp.rl.rewards.instruction import check_constraints
from oellm_autoexp.rl.rewards.math_verifier import answers_equivalent, extract_answer

from ..schema import stable_hash
from .common import Usage, check_assistant, conv_row, message, parse_json, record, run_items
from .problems import SOLVE_SUFFIX, augment_if

MATH_TOPICS = ["number theory (divisibility, modular arithmetic)", "combinatorics (counting with restrictions)",
               "probability with finite sample spaces", "plane geometry (triangles, circles, areas)",
               "algebra (polynomials, roots, Vieta)", "inequalities and optimization", "sequences and recurrences",
               "functional equations (integer answer)", "coordinate geometry", "3D geometry (volumes)",
               "logarithms and exponentials", "complex numbers", "word problems with rates and mixtures",
               "graph theory counting", "digits and number representations"]

EVOLVE = {
    "harder": "Write a HARDER variant of the seed problem: add a constraint, generalize it, or require one more "
              "reasoning step. It must not be solvable by the seed's answer.",
    "combine": "Write a new problem that COMBINES the ideas of the two seed problems into one.",
    "transfer": "Write a new problem that uses the seed's core idea in a DIFFERENT setting or domain.",
    "topic": "Write a new competition-style problem on the topic: {topic}.",
}

MATH_PROPOSE = """You write new math problems for a training set. {task}

Requirements: self-contained, unambiguous, a single final answer that is a number or a short closed-form \
expression (no proofs, no multiple parts), not copied from any known competition. Solve it carefully yourself.
{seeds}
Return one JSON object and nothing else: {{"problem": "...", "answer": "..."}}"""

CODE_TOPICS = ["string processing", "arrays and prefix sums", "sorting and greedy choices", "hash maps and counting",
               "two pointers", "binary search on the answer", "simple dynamic programming", "graphs (BFS / DFS)",
               "simulation with careful edge cases", "math and number theory", "intervals and sweeps",
               "stacks and parsing", "grids", "bit manipulation", "dates and times without libraries"]

CODE_PROPOSE = """Write a new programming problem for a training set: topic {topic}, difficulty {level}.

The program reads from standard input and writes to standard output. Give:
- "problem": the full statement with input / output format, constraints, and 2 examples;
- "solution": a correct, efficient Python 3 reference solution (reads stdin, prints the answer; standard library only);
- "examples": the 2 examples of the statement as [{{"input": "...", "output": "..."}}];
- "inputs": 8 further test inputs (strings, exactly in the input format), including edge cases (minimum sizes, \
duplicates, extremes) and a few larger ones (but each under 2000 characters).
Return one JSON object and nothing else: {{"problem": "...", "solution": "...", "examples": [...], "inputs": [...]}}"""

IF_TASK = """Write one realistic request a user might send to an AI assistant about: {topic}. It should ask for \
a piece of writing or an explanation of moderate length (not a yes/no question, not code). Output only the request."""

TOOL_PROPOSE = """Create a small data-analysis task for an AI agent that has a Python interpreter and a file \
system. Theme: {theme}.

Give:
- "files": 1-2 data files as {{"name": "content"}} (CSV or JSON, 25-60 records), realistic and slightly messy \
(inconsistent capitalisation, a few missing values, a duplicate record, mixed units or date formats), plus \
"README.md" explaining the columns and how to treat the messy values;
- "question": one question whose answer needs computation over the data after cleaning (an aggregate, a ranking, \
a filter + count), with a single short answer (a number, an id or a name);
- "program": a Python 3 program that reads the files from the current directory, applies the README rules and \
prints ONLY the answer.
Return one JSON object and nothing else: {{"files": {{...}}, "question": "...", "program": "..."}}"""

TOOL_THEMES = ["sensor readings", "online shop orders", "library loans", "train delays", "hospital appointments",
               "football match results", "energy meter data", "student grades", "warehouse stock movements",
               "website sessions", "weather station logs", "bike rentals", "museum visitors", "restaurant bills"]

TOOL_PROMPT = ("The workspace contains {names} and a README.md that explains the data and how to treat messy "
               "values. {question}\n\nUse the tools to inspect the files and compute the answer (Python 3 is "
               "available). Give only the final answer inside <answer></answer> tags.")


def _sandbox():
    from oellm_autoexp.rl.sandbox import Sandbox, SandboxConfig

    return Sandbox(SandboxConfig(timeout_s=10, cpu_time_s=10, require=("fs",)))


async def run_program(sandbox, code: str, stdin: str = "", files: Mapping[str, str] | None = None,
                      timeout: float = 10) -> tuple[bool, str]:
    from oellm_autoexp.rl.sandbox import Workspace

    with Workspace.create(None, prefix="synth_") as ws:
        if files:
            ws.write_files(dict(files))
        (ws.root / "prog.py").write_text(code, encoding="utf-8")
        res = await sandbox.run([sandbox.python, "-u", "prog.py"], ws, stdin=stdin, timeout=timeout)
        return bool(res.ok), res.stdout


def _norm(s: str) -> list[str]:
    return (s or "").split()


# ------------------------------------------------------------------------------------------------ math

async def gen_math(teacher, it: Mapping, u: Usage, k: int = 3, min_agree: int = 2) -> dict:
    task = EVOLVE[it["op"]].format(topic=it.get("topic", ""))
    seeds = "".join(f"\nSeed problem {i + 1}:\n{s}\n" for i, s in enumerate(it.get("seeds", [])))
    rep = await teacher.ask([{"role": "user", "content": MATH_PROPOSE.format(task=task, seeds=seeds)}], think=True,
                            key=(it["id"], "propose"), usage=u, role="proposer")
    prop = parse_json(rep.content)
    if not isinstance(prop, dict) or not prop.get("problem") or prop.get("answer") in (None, ""):
        return record("prob_math", it["id"], None, ["no_proposal"], u, op=it["op"])
    problem, answer = str(prop["problem"]).strip(), str(prop["answer"]).strip()
    prompt = problem + "\n\n" + SOLVE_SUFFIX
    sols = []
    for j in range(k):
        r = await teacher.ask([{"role": "user", "content": prompt}], think=True, key=(it["id"], "solve", j), usage=u,
                              role="solver")
        m, prob = check_assistant(r, prompt, True)
        pred = extract_answer(m["content"]) if m is not None else None
        sols.append({"msg": m, "pred": pred, "agree": bool(pred is not None and answers_equivalent(pred, answer)),
                     "problems": prob})
    agree = sum(s["agree"] for s in sols)
    preds = collections.Counter(str(s["pred"]) for s in sols if s["pred"] is not None)
    drop = [] if agree >= min_agree else ["no_agreement"]
    task_row = {"id": f"synthmath:{it['id']}", "source": "synth_math_ds41", "domain": "math", "prompt": prompt,
                "verifier": {"type": "math", "answer": answer}, "licence": "generated (DeepSeek-V4.1-Flash, MIT)",
                "language": "en", "meta": {"op": it["op"], "seed_ids": it.get("seed_ids"), "topic": it.get("topic"),
                                           "teacher_pass_rate": round(agree / k, 3)}}
    good = [s for s in sols if s["agree"] and s["msg"] is not None and not s["problems"]]
    rows = [conv_row(f"synthmath:{it['id']}#sol", "synth_math", [message("user", prompt), good[0]["msg"]],
                     teacher=teacher.name, task_id=task_row["id"], verify={"correct": True})] if good else []
    return record("prob_math", it["id"], rows if not drop else None, drop, u, task=task_row if not drop else None,
                  op=it["op"], pass_rate=round(agree / k, 3), answers=dict(preds), proposed=answer)


def math_items(seeds: Sequence[Mapping], n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        op = ["harder", "combine", "transfer", "topic"][i % 4]
        picks = rng.sample(list(seeds), 2 if op == "combine" else 1) if op != "topic" else []
        out.append({"id": f"m{seed}_{i}", "op": op, "topic": rng.choice(MATH_TOPICS),
                    "seeds": [p["prompt"].split("\n\nPlease reason")[0] for p in picks],
                    "seed_ids": [p["id"] for p in picks]})
    return out


# ------------------------------------------------------------------------------------------------ code

TRIVIAL = {"empty": "pass\n", "echo": "import sys\nsys.stdout.write(sys.stdin.read())\n", "zero": "print(0)\n"}


async def gen_code(teacher, it: Mapping, u: Usage, sandbox) -> dict:
    rep = await teacher.ask([{"role": "user", "content": CODE_PROPOSE.format(topic=it["topic"], level=it["level"])}],
                            think=True, key=(it["id"], "propose"), usage=u, role="proposer")
    p = parse_json(rep.content)
    if not isinstance(p, dict) or not all(p.get(x) for x in ("problem", "solution", "inputs")):
        return record("prob_code", it["id"], None, ["no_proposal"], u, topic=it["topic"])
    sol = str(p["solution"])
    inputs = [str(x) for x in p.get("inputs", []) if isinstance(x, (str, int, float))][:12]
    examples = [e for e in p.get("examples", []) if isinstance(e, dict) and "input" in e and "output" in e]
    drop, cases = [], []
    for e in examples:
        ok, out = await run_program(sandbox, sol, str(e["input"]))
        if not ok or _norm(out) != _norm(str(e["output"])):
            drop.append("example_mismatch")
            break
    for x in [str(e["input"]) for e in examples] + inputs:
        ok, out = await run_program(sandbox, sol, x)
        if not ok:
            drop.append("solution_failed")
            break
        cases.append({"input": x, "output": out})
    if not drop:
        if len(cases) < 6:
            drop.append("few_cases")
        if len({tuple(_norm(c["output"])) for c in cases}) < 2:
            drop.append("constant_output")
        for name, prog in TRIVIAL.items():
            passed = 0
            for c in cases:
                ok, out = await run_program(sandbox, prog, c["input"])
                passed += ok and _norm(out) == _norm(c["output"])
            if passed == len(cases):
                drop.append(f"trivial_{name}_passes")
    task_row = {"id": f"synthcode:{it['id']}", "source": "synth_code_ds41", "domain": "code",
                "prompt": str(p["problem"]).strip(), "verifier": {"type": "code", "mode": "io", "cases": cases,
                                                                   "timeout_s": 10},
                "licence": "generated (DeepSeek-V4.1-Flash, MIT)", "language": "en",
                "meta": {"topic": it["topic"], "level": it["level"], "n_cases": len(cases)}}
    return record("prob_code", it["id"], None, drop, u,
                  task=task_row if not drop else None, topic=it["topic"], n_cases=len(cases),
                  reference_solution=sol if not drop else None)


# ------------------------------------------------------------------------------------------------ IF

async def gen_if(teacher, it: Mapping, u: Usage) -> dict:
    rep = await teacher.ask([{"role": "user", "content": IF_TASK.format(topic=it["topic"])}], think=False,
                            key=(it["id"], "task"), usage=u, role="proposer", max_tokens=400)
    base = (rep.content or "").strip().strip('"')
    if not base:
        return record("prob_if", it["id"], None, ["no_task"], u)
    from ..schema import PoolItem

    aug = augment_if([PoolItem(id=it["id"], source="synth_if", domain="if", prompt=base)], n_constraints=(2, 4),
                     seed=stable_hash(it["id"]) % 1000)[0]
    r = await teacher.ask([{"role": "user", "content": aug.prompt}], think=False, key=(it["id"], "answer"), usage=u)
    m, prob = check_assistant(r, aug.prompt, False, "en")
    if m is not None and not all(check_constraints(m["content"], aug.verifier["constraints"])):
        prob.append("infeasible_or_failed")
    drop = prob if m is not None else (prob or ["rejected"])
    task_row = {"id": f"synthif:{it['id']}", "source": "synth_if_ds41", "domain": "if", "prompt": aug.prompt,
                "verifier": aug.verifier, "licence": "generated (DeepSeek-V4.1-Flash, MIT)", "language": "en",
                "meta": {"constraints": aug.meta["constraints"], "topic": it["topic"]}}
    row = conv_row(f"synthif:{it['id']}#ans", "synth_if", [message("user", aug.prompt), m],
                   thinking_level="no_think", teacher=teacher.name, task_id=task_row["id"]) if m is not None else None
    return record("prob_if", it["id"], row, drop, u, task=task_row if not drop else None,
                  constraints=aug.meta["constraints"])


# ------------------------------------------------------------------------------------------------ tool

def _perturbed(files: Mapping[str, str], how: str = "even") -> dict:
    """The data files with a subset of the records (even / odd / first half / second half)."""
    def pick(rows):
        n = len(rows)
        return {"even": rows[::2], "odd": rows[1::2], "head": rows[: n // 2], "tail": rows[n // 2:]}[how]

    out = {}
    for name, content in files.items():
        if name.endswith(".csv"):
            lines = content.splitlines()
            out[name] = "\n".join(lines[:1] + pick(lines[1:])) + "\n"
        elif name.endswith(".json"):
            try:
                data = json.loads(content)
                out[name] = json.dumps(pick(data) if isinstance(data, list) else data)
            except json.JSONDecodeError:
                out[name] = content
        else:
            out[name] = content
    return out


async def gen_tool(teacher, it: Mapping, u: Usage, sandbox) -> dict:
    rep = await teacher.ask([{"role": "user", "content": TOOL_PROPOSE.format(theme=it["theme"])}], think=True,
                            key=(it["id"], "propose"), usage=u, role="proposer")
    p = parse_json(rep.content)
    if not isinstance(p, dict) or not isinstance(p.get("files"), dict) or not p.get("question") or \
            not p.get("program"):
        return record("prob_tool", it["id"], None, ["no_proposal"], u, theme=it["theme"])
    files = {str(k): v if isinstance(v, str) else json.dumps(v, indent=1) for k, v in p["files"].items()}
    drop = []
    if "README.md" not in files:
        drop.append("no_readme")
    ok, out = await run_program(sandbox, str(p["program"]), files=files)
    ans = out.strip()
    if not ok or not ans or len(ans.split()) > 6 or "\n" in ans:
        drop.append("program_failed_or_long_answer")
    else:
        # an argmax answer can survive one subset legitimately: the answer must change under at least one of
        # four subsets (a program that ignores the data never changes)
        changed = False
        for how in ("even", "odd", "head", "tail"):
            ok2, out2 = await run_program(sandbox, str(p["program"]), files=_perturbed(files, how))
            if not ok2 or out2.strip() != ans:
                changed = True
                break
        if not changed:
            drop.append("answer_ignores_data")
    try:
        verifier = {"type": "numeric", "value": float(ans), "abs_tol": 0.01 if "." in ans else 0}
    except ValueError:
        verifier = {"type": "short_answer", "answers": [ans], "match": "contains", "max_extra_tokens": 3}
    names = " and ".join(sorted(n for n in files if n != "README.md"))
    task_row = {"id": f"synthtool:{it['id']}", "source": "synth_tool_ds41", "domain": "tool",
                "prompt": TOOL_PROMPT.format(names=names, question=str(p["question"]).strip()),
                "tools": ["fs", "exec"], "workspace": {"files": files}, "verifier": verifier,
                "licence": "generated (DeepSeek-V4.1-Flash, MIT)", "meta": {"theme": it["theme"]}}
    return record("prob_tool", it["id"], None, drop, u,
                  task=task_row if not drop else None, theme=it["theme"], answer=ans)


# ------------------------------------------------------------------------------------------------ entry

async def run(teacher, aux, items: Sequence[Mapping], n: int | None = 20, seed: int = 0, skip: set = frozenset(),
              concurrency: int = 4, on_record=None, domain: str = "math", k: int = 3, min_agree: int = 2,
              **_) -> list[dict]:
    """``domain``: math (items = seed problems with "prompt"), code / if / tool: topic items ({"id", "topic"
    [, "level"]} / {"id", "theme"}, cool2t_items.py kind ``topics``) or, without items, topics from the seed."""
    rng = random.Random(seed)
    n = n or 20
    sandbox = _sandbox() if domain in ("code", "tool") else None
    if domain == "math":
        todo, fn = math_items(items, n, seed), lambda it: gen_math(teacher, it, Usage(), k, min_agree)
    elif domain == "code":
        todo = [dict(it) for it in items if it.get("topic")] or [
            {"id": f"c{seed}_{i}", "topic": CODE_TOPICS[i % len(CODE_TOPICS)],
             "level": rng.choice(["easy", "medium", "medium", "hard"])} for i in range(n)]
        fn = lambda it: gen_code(teacher, it, Usage(), sandbox)  # noqa: E731
    elif domain == "if":
        from .topics import TOPICS

        todo = [dict(it) for it in items if it.get("topic")] or [
            {"id": f"i{seed}_{i}", "topic": rng.choice(TOPICS)} for i in range(n)]
        fn = lambda it: gen_if(teacher, it, Usage())  # noqa: E731
    elif domain == "tool":
        todo = [dict(it) for it in items if it.get("theme")] or [
            {"id": f"t{seed}_{i}", "theme": TOOL_THEMES[i % len(TOOL_THEMES)]} for i in range(n)]
        fn = lambda it: gen_tool(teacher, it, Usage(), sandbox)  # noqa: E731
    else:
        raise ValueError(domain)
    return await run_items(todo, n, skip, concurrency, on_record, fn)
