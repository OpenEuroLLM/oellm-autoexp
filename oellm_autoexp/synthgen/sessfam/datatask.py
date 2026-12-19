"""Family 1: teacher-designed executable data-analysis tasks (session_families.md §3.1).

Design (teacher, thinking): ``generate.py`` (materializes realistic, messy data files + README.md from a seed),
``solution.py`` (the reference: reads the files, prints {"q1": answer, ...}) and 2-4 questions in the user's voice.
Validation (sandbox): generate twice with the same seed (identical files = reproducible), run the reference,
type / size / triviality checks, held-out file / prompt signatures. Solve: the teacher answers the questions one
user turn after the other in the workspace with fs + exec tools; each answer is checked (numeric / short_answer).
generate.py and solution.py never reach the workspace.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping

from .common import (Heldout, drop_record, exec_files, finish, lang_check, parse_files, parse_json_tag, pick,
                     safe_relpath, solve_session, usage_tool_format, SYSTEM_VARIANTS)

GEN = "sess_data"

DESIGN = """You design a realistic, self-contained data-analysis task. An AI assistant will later get ONLY the data \
files and README.md in a workspace (with a shell and Python 3 incl. pandas) and must answer the user's questions.

Task facets:
- The user: {persona}
- Domain / topic: {domain} / {topic}
- Data: {shape}, stored as {fmt}, about {rows} records in total
- Messiness the data must contain: {mess}
- Question kinds to choose from: {questions}
- Number of questions: {n}

Write exactly these parts:

1. <file name="generate.py"> ... </file>
   A Python 3 script (standard library only) that writes the data files and a README.md into the current
   directory. It reads an integer seed from sys.argv[1] and uses only random.Random(seed) for randomness, so the
   same seed always produces identical files (no time / uuid / hash randomization; fixed dates). Values must look
   real for the domain (plausible names, places, amounts, dates). The messiness above must really be in the data.
   README.md explains the files and columns like a colleague would, including the rules needed to answer correctly
   (which records to exclude, how duplicates / corrections / units are treated) -- but never the answers. Keep all
   files together under 1 MB. Use descriptive file names (no generic data.csv) and print nothing.

2. <file name="solution.py"> ... </file>
   The reference solution: reads the generated files (standard library, pandas allowed), applies the README rules
   and prints ONE line: a JSON object {{"q1": <answer>, "q2": <answer>, ...}}. Numbers rounded as the question
   asks; text answers exactly as they appear after cleaning; lists as JSON arrays of strings.

3. <questions>[{{"id": "q1", "type": "number" | "text" | "list", "decimals": <int, numbers only>,
                 "message": "<the user's message>"}}, ...]</questions>
   The messages are written by the user described above, in their own voice. The first message briefly says what
   the data is and what they need; later messages are natural follow-ups in the same conversation ("thanks -- now
   ..."). Every message says how to format the answer (rounding, unit, list order if any) and asks for the final
   answer inside <answer></answer> tags. Each question needs the files and the README rules (ignoring the
   messiness must give a different result); no answer may be readable from a single cell, and the messages must
   not contain the answers.
"""

MAX_TOTAL = 1_500_000
MAX_FILE = 1_200_000


def design_prompt(it: Mapping) -> str:
    from .common import lang_design_note

    f = it["facets"]
    return DESIGN.format(persona=f["persona"], domain=f["domain"], topic=f["topic"], shape=f["shape"], fmt=f["fmt"],
                         rows=f["rows"], mess="; ".join(f["mess"]), questions="; ".join(f["questions"]),
                         n=f["n_questions"]) + lang_design_note(f)


def parse_design(text: str) -> tuple[dict | None, str]:
    files = parse_files(text)
    qs = parse_json_tag(text, "questions")
    if "generate.py" not in files or "solution.py" not in files:
        return None, "design_invalid:files"
    if not isinstance(qs, list) or not (2 <= len(qs) <= 5):
        return None, "design_invalid:questions"
    out = []
    for i, q in enumerate(qs):
        if not isinstance(q, dict) or not str(q.get("message") or "").strip():
            return None, "design_invalid:question"
        typ = str(q.get("type") or "number")
        if typ not in ("number", "text", "list"):
            return None, "design_invalid:qtype"
        out.append({"id": str(q.get("id") or f"q{i + 1}"), "type": typ, "message": str(q["message"]).strip(),
                    "decimals": q.get("decimals")})
    if len({q["id"] for q in out}) != len(out):
        return None, "design_invalid:qids"
    return {"generate": files["generate.py"], "solution": files["solution.py"], "questions": out}, ""


def _values(b: bytes) -> set[float]:
    """Every number written in a file, read with '.' or ',' as the decimal mark and either as a group separator."""
    out: set[float] = set()
    for t in re.findall(r"-?\d[\d.,]*\d|-?\d", b.decode("utf-8", "replace")):
        for cand in (t.replace(",", ""), t.replace(".", "").replace(",", "."), t.replace(",", ".")):
            try:
                out.add(round(float(cand), 9))
            except ValueError:
                pass
    return out


def verifier_of(q: Mapping, ans: Any) -> tuple[dict | None, str]:
    """(verifier spec, answer text) of one question; None + reason when the reference answer is unusable."""
    if q["type"] == "number":
        try:
            v = float(ans)
        except (TypeError, ValueError):
            return None, "answer_type"
        if not math.isfinite(v):
            return None, "answer_type"
        d = q.get("decimals")
        d = int(d) if isinstance(d, (int, float)) and 0 <= int(d) <= 6 else 2
        tol = 0.5 * 10 ** (-d) + 1e-9 if d > 0 else 0.5
        return {"type": "numeric", "value": v, "abs_tol": tol}, f"{v:.{d}f}" if d > 0 else f"{round(v)}"
    if q["type"] == "list":
        if not isinstance(ans, list) or not ans or len(ans) > 12 or not all(str(a).strip() for a in ans):
            return None, "answer_type"
        text = ", ".join(str(a).strip() for a in ans)
        if any("," in str(a) for a in ans):
            return None, "answer_type"
        return {"type": "short_answer", "answers": [text], "kind": "set"}, text
    text = str(ans if ans is not None else "").strip()
    if not text or len(text) > 80:
        return None, "answer_type"
    return {"type": "short_answer", "answers": [text], "match": "exact"}, text


def trivial(q: Mapping, ans_text: str, data: Mapping[str, bytes]) -> bool:
    """The answer is in the question, or a precise number appears verbatim in the data (a look-up, not a
    computation)."""
    from oellm_autoexp.rl.rewards.env_answers import normalize

    na = normalize(ans_text)
    if na and (f" {na} " in f" {normalize(q['message'])} "):
        return True
    if q["type"] == "number":
        try:
            v = float(ans_text)
        except ValueError:
            return False
        digits = len(re.sub(r"[^0-9]", "", ans_text.lstrip("-0").replace(".", "")))
        if v != int(v) and digits >= 4:     # a precise non-integer value (e.g. 1234.56) found verbatim = a look-up
            vals = set().union(*(_values(b) for b in data.values() if b)) if data else set()
            return round(v, 9) in vals
    return False


async def validate(design: Mapping, seed: int, *, sandbox_cfg: Mapping | None, heldout: Heldout,
                   timeout: float = 90.0) -> tuple[dict | None, str, dict]:
    """Run the design in the sandbox -> (workspace files, '', info) or (None, reason, info)."""
    gen = {"generate.py": design["generate"]}
    r1 = await exec_files(gen, f"python3 -B generate.py {seed} >/dev/null", sandbox_cfg=sandbox_cfg,
                          timeout=timeout)
    info: dict = {"gen_rc": r1.returncode}
    if not r1.ok:
        info["stderr"] = r1.stderr[-600:]
        return None, "solution_failed:generate", info
    data = {k: v for k, v in r1.files.items() if k != "generate.py"}
    if "README.md" not in data or len(data) < 2:
        return None, "no_readme", info
    if any(v is None or len(v) > MAX_FILE for v in data.values()) or sum(len(v) for v in data.values()) > MAX_TOTAL:
        return None, "design_invalid:size", info
    if not all(safe_relpath(k) for k in data):
        return None, "design_invalid:paths", info
    r2 = await exec_files(gen, f"python3 -B generate.py {seed} >/dev/null", sandbox_cfg=sandbox_cfg, timeout=timeout)
    if {k: v for k, v in r2.files.items() if k != "generate.py"} != data:
        return None, "design_invalid:nondeterministic", info
    r3 = await exec_files({**data, "solution.py": design["solution"]}, "python3 -B solution.py",
                          sandbox_cfg=sandbox_cfg, timeout=timeout, snapshot=False)
    lines = [ln for ln in r3.stdout.strip().splitlines() if ln.strip()]
    try:
        answers = json.loads(lines[-1]) if r3.ok and lines else None
    except json.JSONDecodeError:
        answers = None
    if not isinstance(answers, dict):
        info["stderr"] = r3.stderr[-600:]
        return None, "solution_failed:reference", info
    segs = []
    for q in design["questions"]:
        if q["id"] not in answers:
            return None, "solution_failed:missing_answer", info
        ver, text = verifier_of(q, answers[q["id"]])
        if ver is None:
            return None, f"design_invalid:{text}", info
        if trivial(q, text, data):
            info["trivial"] = f"{q['id']}: answer {text!r}"
            return None, "trivial_answer", info
        segs.append({"q": q, "verifier": ver, "answer": text})
    hit = heldout.hits(files=data, prompts=[q["message"] for q in design["questions"]])
    if hit:
        info["heldout"] = hit[:5]
        return None, "hidden_heldout", info
    info.update(files=sorted(data), bytes=sum(len(v) for v in data.values()), answers=[s["answer"] for s in segs])
    return {"files": data, "segments": segs}, "", info


def build_session(item: Mapping, v: Mapping) -> dict:
    segs = [{"prompt": s["q"]["message"], "verifier": s["verifier"], "must_keep": ["<answer>"]}
            for s in v["segments"]]
    return {"id": item["id"], "family": "data_task", "tools": ["fs", "exec"], "workspace": {"files": v["files"]},
            "segments": segs, "meta": {"answers": [s["answer"] for s in v["segments"]]}}


async def run_item(item: Mapping, ctx, cfg) -> dict:
    """Design -> validate (+ repair turns) -> solve one item (``cfg``: the generator config)."""
    from oellm_autoexp.traces.synth.common import Usage

    from .common import design_loop

    u = Usage()
    heldout = Heldout.load(cfg.heldout)
    seed = int(ctx.seed) % 100000 + 7

    async def check(design):
        return await validate(design, seed, sandbox_cfg=cfg.sandbox, heldout=heldout)

    _d, v, why, info, _r = await design_loop(ctx, cfg, item, design_prompt(item), parse_design, check, u)
    if v is None:
        return drop_record(GEN, item, [why], usage_tool_format(u), validation=info)
    session = build_session(item, v)
    rec = await solve_session(session, ctx, gen=GEN, env=cfg.env, sandbox_cfg=cfg.sandbox,
                              client_config=cfg.client_config,
                              system=pick(SYSTEM_VARIANTS, item["id"], "system"),
                              if_turns=getattr(cfg, "if_turns", None), plan_key=str(item["id"]),
                              lang=(item.get("facets") or {}).get("lang"))
    lang_check(rec, item)
    return finish(rec, item, usage_tool_format(u), validation=info,
                  opening=session["segments"][0]["prompt"][:300], files=info.get("files"),
                  n_segments=len(session["segments"]))


__all__ = ["run_item", "design_prompt", "parse_design", "validate", "verifier_of", "build_session", "GEN"]
