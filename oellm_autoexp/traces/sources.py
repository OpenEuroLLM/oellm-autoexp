"""Prompt-pool builder: open prompt sets and our RL environment tasks -> one schema
(schema.PoolItem).

A source is configured as (config/posttrain/traces/pool_*.yaml)::

    - name: numina15                 # unique, [A-Za-z0-9_.-]
      path: /data/NuminaMath-1.5/data/*.parquet   # local files (jsonl[.gz] / json / parquet)
      # or hf: {repo: AI-MO/NuminaMath-1.5, split: train, config: null}  (datasets streaming;
      # only where there is internet, e.g. the JUPITER login node)
      adapter: math                  # math | mcq | code | ifeval | rl_task | chat
      domain: math                   # default from the adapter
      licence: apache-2.0
      language: en
      limit: 100000                  # rows read (after filters)
      sample: 0.1                    # keep this fraction (seeded, by row id)
      fields: {prompt: problem, answer: answer, id: null}   # adapter-specific field names
      where: {question_type: math-word-problem}            # row filters: equality or list
      meta_fields: [source, problem_type]                  # copied into meta

Adapters return None for rows they cannot turn into a verifiable item (no answer, proof
problems, multiple-choice without a key, unmapped IF constraints); the counts per reason go
into the stage's stats.
"""

from __future__ import annotations

import ast
import glob
import gzip
import json
import os
import random
import re
from collections import Counter
from typing import Any, Callable, Iterator, Mapping

from .schema import PoolItem, stable_hash

# ---------------------------------------------------------------- reading


def iter_rows(path: str) -> Iterator[dict]:
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            yield from pf.read_row_group(rg).to_pylist()
        return
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        if path.endswith((".json", ".json.gz")):
            data = json.load(fh)
            yield from (data if isinstance(data, list) else data.get("data", data.get("rows", [])))
            return
        for line in fh:
            if line.strip():
                yield json.loads(line)


def source_rows(src: Mapping[str, Any]) -> Iterator[dict]:
    if src.get("hf"):
        from datasets import load_dataset  # only where there is internet / a local HF cache

        hf = src["hf"]
        ds = load_dataset(hf["repo"], hf.get("config"), split=hf.get("split", "train"), streaming=True)
        yield from ds
        return
    pats = src["path"] if isinstance(src["path"], list) else [src["path"]]
    files = sorted({f for p in pats for f in glob.glob(os.path.expanduser(os.path.expandvars(p)), recursive=True)})
    if not files:
        raise FileNotFoundError(f"source {src.get('name')}: no files match {src['path']}")
    for f in files:
        yield from iter_rows(f)


def _get(row: Mapping, key: str | None, default=None):
    """Dotted field access ("reward_model.ground_truth"); JSON strings are decoded on the way."""
    if not key:
        return default
    cur: Any = row
    for part in key.split("."):
        if isinstance(cur, str):
            try:
                cur = json.loads(cur)
            except ValueError:
                return default
        if isinstance(cur, Mapping):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return default
        if cur is None:
            return default
    return cur


def _first(row: Mapping, keys) -> Any:
    for k in ([keys] if isinstance(keys, str) else keys):
        v = _get(row, k)
        if v not in (None, "", []):
            return v
    return None


def _loads(x):
    """JSON string -> value; Python-literal strings (IF_multi_constraints ``ground_truth``) too."""
    if isinstance(x, str):
        try:
            return json.loads(x)
        except ValueError:
            s = x.strip()
            if s[:1] in "[{" and len(s) < 200_000:
                try:
                    return ast.literal_eval(s)
                except (ValueError, SyntaxError, MemoryError, RecursionError):
                    pass
            return x
    return x


def _text_of_messages(msgs) -> str | None:
    msgs = _loads(msgs)
    if isinstance(msgs, list) and msgs and isinstance(msgs[0], Mapping):
        users = [m.get("content") or m.get("value") for m in msgs
                 if (m.get("role") or m.get("from")) in ("user", "human")]
        return users[0] if users else None
    return None


class Skip(Exception):
    """Row is not usable; the message is the stats reason."""


# ---------------------------------------------------------------- adapters

PROMPT_KEYS = ("prompt", "problem", "question", "query", "instruction", "input")


def _prompt(row: Mapping, fields: Mapping) -> str:
    p = _first(row, fields.get("prompt", PROMPT_KEYS))
    if p is None and "messages" in row:
        p = _text_of_messages(row["messages"])
    if isinstance(p, list):  # chat-format prompt fields (verl / RLVR style)
        p = _text_of_messages(p)
    if not isinstance(p, str) or not p.strip():
        raise Skip("no prompt")
    return p.strip()


MATH_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."  # = rl/agents.py
MCQ_SUFFIX = "Answer with the letter of the correct option in \\boxed{}."
CODE_SUFFIX_TESTS = "Write the solution as a single ```python code block."
CODE_SUFFIX_IO = ("Write a Python 3 program that reads from standard input and writes to standard output, in a "
                  "single ```python code block.")
INSTRUCTION_SUFFIXES = (MATH_SUFFIX, MCQ_SUFFIX, CODE_SUFFIX_TESTS, CODE_SUFFIX_IO)
_PROOF = re.compile(r"\b(prove|show that|demonstrate that|proof)\b", re.I)


def adapt_math(row: Mapping, fields: Mapping, opts: Mapping) -> dict:
    prompt = _prompt(row, fields)
    ans = _first(row, fields.get("answer", ("answer", "expected_answer", "final_answer",
                                            "reward_model.ground_truth", "ground_truth")))
    if ans is None and fields.get("solution", "solution"):
        sol = _get(row, fields.get("solution", "solution"))
        if isinstance(sol, str):
            from oellm_autoexp.rl.rewards.math_verifier import extract_boxed

            ans = extract_boxed(sol)
    if isinstance(ans, list) and len(ans) == 1:
        ans = ans[0]
    if ans is not None and opts.get("answer_regex"):  # e.g. GSM8K "#### 72": r"####\s*(.+)$"
        m = re.search(opts["answer_regex"], str(ans), re.S | re.M)
        ans = m.group(1).strip().replace(",", "") if m else None
    if ans is None or (isinstance(ans, str) and not ans.strip()):
        raise Skip("no answer")
    ans = str(ans).strip()
    if ans.lower() in ("proof", "notfound", "none", "n/a") or (
            opts.get("drop_proofs", True) and _PROOF.search(prompt) and len(ans) > 60):
        raise Skip("proof / no closed answer")
    if len(ans) > int(opts.get("max_answer_chars", 120)):
        raise Skip("answer too long to verify")
    suffix = opts.get("suffix", MATH_SUFFIX)
    if suffix and "boxed" not in prompt:
        prompt = f"{prompt}\n\n{suffix}"
    return {"prompt": prompt, "verifier": {"type": "math", "answer": ans}}


_LETTER = re.compile(r"^\(?([A-J])\)?[.:]?$")


def adapt_mcq(row: Mapping, fields: Mapping, opts: Mapping) -> dict:
    """Multiple choice: the options are appended to the prompt as "A. ..." and the key is checked
    with the answer verifier (exact letter in <answer> / boxed / last line)."""
    prompt = _prompt(row, fields)
    options = _loads(_get(row, fields.get("options", "options")))
    key = _first(row, fields.get("answer", ("answer", "label", "correct")))
    if key is None:
        raise Skip("no answer key")
    letters = "ABCDEFGHIJ"
    if isinstance(options, list) and options:
        if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
            key = letters[int(key)]
        elif isinstance(key, str) and key in options:
            key = letters[options.index(key)]
        prompt = prompt + "\n\n" + "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(options))
    m = _LETTER.match(str(key).strip())
    if not m:
        # free-form answer (e.g. NaturalReasoning reference answers): short ones only, F1-scored
        ref = str(key).strip()
        if len(ref) > int(opts.get("max_answer_chars", 120)):
            raise Skip("reference answer too long to verify")
        return {"prompt": prompt, "verifier": {"type": "answer", "math": ref}
                if opts.get("numeric") else {"type": "answer", "f1": [ref]}}
    suffix = opts.get("suffix", MCQ_SUFFIX)
    return {"prompt": prompt + ("\n\n" + suffix if suffix else ""),
            "verifier": {"type": "answer", "exact": [m.group(1)]}}


def _io_cases(row: Mapping, fields: Mapping) -> tuple[list[dict], str | None]:
    tests = _loads(_get(row, fields.get("tests", "input_output")))
    if tests is None:
        tests = _loads(_first(row, ("tests", "test_cases", "public_tests", "private_tests")))
    if isinstance(tests, Mapping) and "inputs" in tests:
        ins, outs = tests.get("inputs") or tests.get("input") or [], tests.get("outputs") or tests.get("output") or []
        return [{"input": i, "output": o} for i, o in zip(ins, outs)], tests.get("fn_name")
    if isinstance(tests, Mapping) and "input" in tests and isinstance(tests["input"], list):
        return [{"input": i, "output": o} for i, o in zip(tests["input"], tests["output"])], None
    if isinstance(tests, list) and tests and isinstance(tests[0], Mapping):
        cases = []
        for t in tests:
            i, o = t.get("input", t.get("stdin")), t.get("output", t.get("expected_output", t.get("stdout")))
            if i is None or o is None:
                continue
            cases.append({"input": i, "output": o})
        return cases, None
    return [], None


def adapt_code(row: Mapping, fields: Mapping, opts: Mapping) -> dict:
    """Code with tests -> rl/rewards code verifier. Supported test forms: stdin/stdout cases
    (TACO / APPS ``input_output`` JSON, code_contests public/private tests, lists of
    {input, output}), call-based cases with ``fn_name`` (turned into asserts on a top-level
    function; ``class Solution`` LeetCode forms are skipped), assert scripts and pytest-style
    ``test_*`` functions (``from solution import`` lines removed: solution and tests run as one
    program)."""
    prompt = _prompt(row, fields)
    max_cases = int(opts.get("max_cases", 20))
    timeout = opts.get("timeout_s", 10)
    test_src = _get(row, fields.get("test_code", "test"))
    if isinstance(test_src, str) and ("def test_" in test_src or "assert" in test_src):
        code = re.sub(r"^\s*from\s+solution\s+import[^\n]*\n", "", test_src, flags=re.M)
        code = re.sub(r"^\s*import\s+pytest[^\n]*\n", "", code, flags=re.M)
        if "pytest." in code:
            raise Skip("tests need pytest features")
        mode = "functions" if "def test_" in code else "assert"
        suffix = opts.get("suffix", CODE_SUFFIX_TESTS)
        return {"prompt": prompt + ("\n\n" + suffix if suffix else ""),
                "verifier": {"type": "code", "mode": mode, "tests": code, "timeout_s": timeout}}
    cases, fn_name = _io_cases(row, fields)
    cases = [c for c in cases if isinstance(c.get("input"), (str, list)) or fn_name]
    if not cases:
        raise Skip("no tests")
    if fn_name:
        if "class Solution" in prompt or opts.get("skip_class", True) and "class Solution" in str(
                _get(row, "starter_code", "")):
            raise Skip("class-based tests")
        lines = []
        for c in cases[:max_cases]:
            args = c["input"] if isinstance(c["input"], list) else [c["input"]]
            out = c["output"][0] if isinstance(c["output"], list) and len(c["output"]) == 1 else c["output"]
            lines.append(f"assert {fn_name}(*{args!r}) == {out!r}")
        suffix = opts.get("suffix", f"Write a Python function `{fn_name}` in a single ```python code block.")
        return {"prompt": prompt + ("\n\n" + suffix if suffix else ""),
                "verifier": {"type": "code", "mode": "assert", "tests": "\n".join(lines),
                             "timeout_s": timeout}}
    norm = []
    for c in cases[:max_cases]:
        i, o = c["input"], c["output"]
        i = "\n".join(i) if isinstance(i, list) else str(i)
        o = "\n".join(o) if isinstance(o, list) else str(o)
        norm.append({"input": i, "output": o})
    suffix = opts.get("suffix", CODE_SUFFIX_IO)
    return {"prompt": prompt + ("\n\n" + suffix if suffix else ""),
            "verifier": {"type": "code", "mode": "io", "cases": norm, "timeout_s": timeout}}


def _rel(relation: str | None, n) -> dict:
    """IFEval relation ("less than" / "at least" / "at most" / "exactly") -> min / max."""
    n = int(n)
    r = (relation or "at least").lower()
    if r == "less than":
        return {"max": n - 1}
    if r == "at most":
        return {"max": n}
    if r in ("exactly", "equal to"):
        return {"min": n, "max": n}
    return {"min": n}


def map_ifeval(iid: str, kw: Mapping | None) -> dict | None:
    """IFEval instruction id + kwargs -> our checker spec (rl/rewards/instruction.py); None when
    we have no checker for it."""
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    name = iid.split(":", 1)[-1]
    if name == "number_words":
        return {"type": "num_words", **_rel(kw.get("relation"), kw["num_words"])}
    if name == "number_sentences":
        return {"type": "num_sentences", **_rel(kw.get("relation"), kw["num_sentences"])}
    if name == "number_paragraphs":
        return {"type": "num_paragraphs", "n": int(kw["num_paragraphs"])}
    if name == "existence":
        return {"type": "keywords_include", "keywords": list(kw["keywords"])}
    if name == "forbidden_words":
        return {"type": "keywords_exclude", "keywords": list(kw["forbidden_words"])}
    if name == "frequency" and "keyword" in kw:
        return {"type": "keyword_frequency", "keyword": kw["keyword"],
                **_rel(kw.get("relation"), kw["frequency"])}
    if name == "letter_frequency":
        return {"type": "letter_frequency", "letter": kw["letter"],
                **_rel(kw.get("let_relation"), kw["let_frequency"])}
    if name == "english_lowercase":
        return {"type": "all_lowercase"}
    if name == "english_capital":
        return {"type": "all_uppercase"}
    if name == "capital_word_frequency":
        return {"type": "capital_words", **_rel(kw.get("capital_relation"), kw["capital_frequency"])}
    if name == "json_format":
        return {"type": "json_format"}
    if name == "title":
        return {"type": "title"}
    if name == "number_bullet_lists":
        return {"type": "num_bullets", "n": int(kw["num_bullets"])}
    if name == "number_highlighted_sections":
        return {"type": "num_highlights", "min": int(kw.get("num_highlights", 1))}
    if name == "multiple_sections":
        return {"type": "num_sections", "n": int(kw["num_sections"]),
                "splitter": kw.get("section_spliter", "SECTION")}
    if name == "end_checker":
        return {"type": "end_phrase", "phrase": kw["end_phrase"]}
    if name == "quotation":
        return {"type": "quotation"}
    if name == "no_comma":
        return {"type": "no_commas"}
    if name == "number_placeholders":
        return {"type": "num_placeholders", "min": int(kw.get("num_placeholders", 1))}
    if name == "postscript":
        return {"type": "postscript", "marker": kw.get("postscript_marker", "P.S.")}
    if name == "repeat_prompt":
        return {"type": "repeat_prompt", "prompt": kw["prompt_to_repeat"]}
    if name == "two_responses":
        return {"type": "two_responses"}
    return None


def adapt_ifeval(row: Mapping, fields: Mapping, opts: Mapping) -> dict:
    """IFEval-style rows: ``instruction_id_list`` + ``kwargs`` (IFEval / RLVR-IFeval
    ``ground_truth`` JSON / IF_multi_constraints), or already-mapped ``constraints``.
    ``options: {official: true}`` keeps the official ids with the vendored official checkers
    (all IFEval / IFTrain / IFBench ids and RLVR ``func_name`` targets) instead of our short ones."""
    prompt = _prompt(row, fields)
    cons = _loads(_get(row, fields.get("constraints", "constraints")))
    if isinstance(cons, list) and cons and isinstance(cons[0], Mapping) and "type" in cons[0]:
        return {"prompt": prompt, "verifier": {"type": "ifeval", "constraints": cons}}
    gt = _loads(_first(row, fields.get("ground_truth", ("ground_truth", "reward_model.ground_truth"))))
    if opts.get("official"):  # official vendored checkers for every id (rl/rewards/ifeval_official)
        from oellm_autoexp.rl.rewards.instruction import constraints_from_ground_truth
        target = gt if gt is not None else {"instruction_id": _loads(row.get("instruction_id_list")),
                                            "kwargs": _loads(row.get("kwargs"))}
        try:
            cons = constraints_from_ground_truth(target, prompt=prompt)
        except (ValueError, TypeError) as exc:
            raise Skip(f"official: {str(exc)[:60]}") from exc
        return {"prompt": prompt, "verifier": {"type": "ifeval", "constraints": cons,
                                               "mode": opts.get("mode", "all")}}
    if isinstance(gt, list) and gt and isinstance(gt[0], Mapping):  # IF_multi_constraints: [{...}]
        gt = gt[0]
    if isinstance(gt, Mapping):
        ids, kws = gt.get("instruction_id") or gt.get("instruction_id_list"), gt.get("kwargs")
    else:
        ids, kws = _loads(row.get("instruction_id_list")), _loads(row.get("kwargs"))
    if isinstance(ids, str):
        ids = [ids]
    if not ids:
        raise Skip("no constraints")
    if isinstance(kws, Mapping) or kws is None:
        kws = [kws] * len(ids) if len(ids) == 1 else [None] * len(ids)
    out = []
    for iid, kw in zip(ids, kws):
        try:
            spec = map_ifeval(iid, kw)
        except (KeyError, TypeError, ValueError):
            spec = None
        if spec is None:
            raise Skip(f"unmapped constraint {iid.split(':', 1)[-1]}")
        out.append(spec)
    return {"prompt": prompt, "verifier": {"type": "ifeval", "constraints": out}}


def adapt_rl_task(row: Mapping, fields: Mapping, opts: Mapping) -> dict:
    """Our RL environment tasks (rl/tasks.py jsonl): tool tasks keep the whole task (the
    generation stage runs them through rl.EpisodeRunner); single-turn tasks become prompt +
    verifier."""
    task = dict(row)
    if task.get("tools") or task.get("workspace") or task.get("mock_api"):
        if "verifier" not in task:
            raise Skip("tool task without verifier")
        return {"task": task, "verifier": task["verifier"], "prompt": None, "domain": "tool"}
    prompt = _prompt(task, fields)
    ver = task.get("verifier") or ({"type": "math", "answer": task["answer"]} if "answer" in task else None)
    if ver is None:
        raise Skip("no verifier")
    return {"prompt": prompt, "verifier": ver}


def adapt_chat(row: Mapping, fields: Mapping, opts: Mapping) -> dict:
    return {"prompt": _prompt(row, fields), "verifier": None}


ADAPTERS: dict[str, tuple[Callable, str]] = {
    "math": (adapt_math, "math"),
    "mcq": (adapt_mcq, "science"),
    "code": (adapt_code, "code"),
    "ifeval": (adapt_ifeval, "if"),
    "rl_task": (adapt_rl_task, "tool"),
    "chat": (adapt_chat, "chat"),
}


def _match(row: Mapping, where: Mapping | None) -> bool:
    """Equality / membership filters; a key with a leading "!" negates (``{"!prompt_type": "benchmark"}``)."""
    for k, v in (where or {}).items():
        if k.startswith("!"):
            got = _get(row, k[1:])
            if (got in v) if isinstance(v, list) else (got == v):
                return False
            continue
        got = _get(row, k)
        if isinstance(v, list):
            if got not in v:
                return False
        elif got != v:
            return False
    return True


def build_source(src: Mapping[str, Any], seed: int = 0) -> tuple[list[PoolItem], dict]:
    """All pool items of one source and its stats {rows, kept, skipped: {reason: n}}."""
    name = src["name"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"bad source name {name!r}")
    fn, default_domain = ADAPTERS[src.get("adapter", "math")]
    fields = src.get("fields") or {}
    opts = src.get("options") or {}
    limit = src.get("limit")
    sample = float(src.get("sample", 1.0))
    meta_fields = src.get("meta_fields") or []
    items: list[PoolItem] = []
    skipped: Counter = Counter()
    rows = 0
    for i, row in enumerate(source_rows(src)):
        if limit is not None and len(items) >= int(limit):
            break
        rows += 1
        if not _match(row, src.get("where")):
            skipped["filtered"] += 1
            continue
        rid = _get(row, fields.get("id")) if fields.get("id") else None
        rid = str(rid) if rid not in (None, "") else f"{i:09d}"
        if sample < 1.0 and (stable_hash(seed, name, rid) % 1_000_000) / 1e6 >= sample:
            skipped["sampled_out"] += 1
            continue
        try:
            out = fn(row, fields, opts)
        except Skip as e:
            skipped[str(e)] += 1
            continue
        except (KeyError, TypeError, ValueError, IndexError) as e:
            skipped[f"error {type(e).__name__}"] += 1
            continue
        meta = {k: _get(row, k) for k in meta_fields if _get(row, k) is not None}
        items.append(PoolItem(
            id=f"{name}:{rid}", source=name, domain=out.pop("domain", src.get("domain", default_domain)),
            prompt=out.get("prompt"), verifier=out.get("verifier"), task=out.get("task"),
            licence=src.get("licence"), language=src.get("language", "en"), meta=meta))
    return items, {"rows": rows, "kept": len(items), "skipped": dict(skipped)}


def build_pool(sources: list[Mapping[str, Any]], seed: int = 0) -> tuple[list[PoolItem], dict]:
    names = [s["name"] for s in sources]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate source names: {names}")
    pool: list[PoolItem] = []
    stats = {}
    for src in sources:
        items, st = build_source(src, seed)
        pool += items
        stats[src["name"]] = st
    random.Random(seed).shuffle(pool)
    return pool, stats
