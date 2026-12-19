"""Data-analysis sessions over REAL tables (rc_longctx_tools_wave2.md §4.1; family ``sess_data_real``).

Items (``rclong_items.py`` pool ``data_tables``): a real table from a licence-clean document (FinePDFs / FineWeb,
ODC-By) as ``header`` + ``rows``, the paragraph before it (``context``), title, URL, language. Unlike
``datatask`` (the teacher invents the data with ``generate.py``), the data here is given: the table is written as
a CSV file of the workspace, exactly as extracted.

Design (teacher, thinking off): README.md (what the table is, its source, the columns, the rules a careful analyst
needs: footnote marks, totals rows, units, empty cells -- only rules true for this table), optionally ONE small
companion file the user prepared (a lookup to join, a list to filter by), ``solution.py`` (reference; reads the
files, prints ``{"q1": ...}``) and 2-4 questions in the user's voice (in the table's language). Validation
(sandbox): the reference runs on the files, typed answers (``datatask.verifier_of``), no answer readable from the
question or a single precise cell (``datatask.trivial``), held-out signatures. Solve: the teacher answers in the
workspace with fs + exec tools, every turn verified (as ``datatask``).
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
from typing import Any, Mapping

from oellm_autoexp.traces.schema import stable_hash

from . import datatask as dt
from .common import (Heldout, drop_record, exec_files, finish, lang_check, lang_design_note, parse_files,
                     parse_json_tag, pick, safe_relpath, solve_session, usage_tool_format, SYSTEM_VARIANTS)

GEN = "sess_data_real"

DESIGN = """You design a data-analysis task over a REAL table. An AI assistant will later get ONLY the files of \
the workspace (with a shell and Python 3 incl. pandas) and must answer the user's questions.

The table comes from: {title} ({url}).
Text around it in the source:
<<<
{context}
>>>
It is stored in the workspace as `{fname}` (CSV, comma-separated, exactly as extracted; cells may contain footnote \
marks, units, thousands separators or empty values):
<<<
{csv}
>>>

Task facets:
- The user: {persona}
- Question kinds to choose from: {questions}
- Number of questions: {n}

Write exactly these parts:

1. <file name="README.md"> ... </file>
   A short note like a colleague would write: what the table is, where it comes from (title and URL above), what
   the columns mean and their units, and the rules needed to answer correctly that are TRUE for this table (e.g.
   ignore a totals row, how to read footnote marks or empty cells) -- but never the answers.
2. Optionally ONE <file name="<descriptive name>.csv"> ... </file> that the user prepared to go with the table (a
   small lookup table to join, or a list of entries to filter by), consistent with the real table. Skip it if it
   would not be natural.
3. <file name="solution.py"> ... </file>
   The reference solution: reads the files (standard library, pandas allowed), applies the README rules and prints
   ONE line: a JSON object {{"q1": <answer>, "q2": <answer>, ...}}. Numbers rounded as the question asks; text
   answers exactly as they appear in the table after cleaning; lists as JSON arrays of strings.
4. <questions>[{{"id": "q1", "type": "number" | "text" | "list", "decimals": <int, numbers only>,
                 "message": "<the user's message>"}}, ...]</questions>
   The messages are written by the user described above, in {lang}, in their own voice. The first message says
   briefly what the data is and what they need; later messages are natural follow-ups. Every message says how to
   format the answer and asks for the final answer inside <answer></answer> tags. Each question needs a real
   computation over the table (filter, aggregate, compare, join, rank) -- no answer may be a single cell, and the
   messages must not contain the answers.
"""


def fname_of(item: Mapping) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", str(item.get("title") or "table").lower()).strip("_")[:40] or "table"
    return f"{base}.csv"


def to_csv(header, rows) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def facets_of(item: Mapping) -> dict:
    """Persona / question kinds / count for a table item (hash of the id over the session taxonomy)."""
    from .facets import load_taxonomy, persona

    tax = load_taxonomy()
    rng = random.Random(stable_hash(item["id"], "realdata"))
    f = {"persona": persona(tax, rng), "questions": sorted(rng.sample(tax["data_task"]["question_kinds"], 4)),
         "n_questions": rng.choice([2, 3, 3, 4]), "lang": item.get("lang") or "en"}
    return f


def cell_value(ans_text: str, item: Mapping) -> bool:
    """A numeric answer that is a value of one table cell (any decimal / grouping reading): a look-up, not an
    analysis (real tables are small, so the datatask rule for precise values only is too weak here)."""
    try:
        v = round(float(ans_text), 6)
    except ValueError:
        return False
    vals: set = set()
    for row in item.get("rows") or []:
        vals |= {round(x, 6) for x in dt._values(" ".join(map(str, row)).encode())}
    return v in vals


def design_prompt(item: Mapping, facets: Mapping) -> str:
    from oellm_autoexp.traces.synth.common import lang_name

    text = to_csv(item["header"], item["rows"])
    return DESIGN.format(title=item.get("title") or "a document", url=item.get("url") or "unknown",
                         context=(item.get("context") or "")[:1500], fname=fname_of(item), csv=text[:12000],
                         persona=facets["persona"], questions="; ".join(facets["questions"]),
                         n=facets["n_questions"], lang=lang_name(facets["lang"])) + lang_design_note(facets)


def parse_design(text: str) -> tuple[dict | None, str]:
    files = parse_files(text)
    qs = parse_json_tag(text, "questions")
    if "solution.py" not in files or "README.md" not in files:
        return None, "design_invalid:files"
    extra = {k: v for k, v in files.items() if k not in ("solution.py", "README.md")}
    if len(extra) > 1 or not all(safe_relpath(k) and k.endswith((".csv", ".tsv", ".json", ".txt")) for k in extra):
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
    return {"readme": files["README.md"], "extra": extra, "solution": files["solution.py"], "questions": out}, ""


async def validate(design: Mapping, item: Mapping, *, sandbox_cfg: Mapping | None, heldout: Heldout,
                   timeout: float = 90.0) -> tuple[dict | None, str, dict]:
    data = {fname_of(item): to_csv(item["header"], item["rows"]).encode(), "README.md": design["readme"].encode(),
            **{k: v.encode() for k, v in design["extra"].items()}}
    info: dict = {"files": sorted(data)}
    r = await exec_files({**{k: v.decode() for k, v in data.items()}, "solution.py": design["solution"]},
                         "python3 -B solution.py", sandbox_cfg=sandbox_cfg, timeout=timeout, snapshot=False)
    lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
    try:
        answers = json.loads(lines[-1]) if r.ok and lines else None
    except json.JSONDecodeError:
        answers = None
    if not isinstance(answers, dict):
        info["stderr"] = r.stderr[-600:]
        return None, "solution_failed:reference", info
    segs = []
    for q in design["questions"]:
        if q["id"] not in answers:
            return None, "solution_failed:missing_answer", info
        ver, text = dt.verifier_of(q, answers[q["id"]])
        if ver is None:
            return None, f"design_invalid:{text}", info
        if dt.trivial(q, text, data) or (q["type"] == "number" and cell_value(text, item)):
            info["trivial"] = f"{q['id']}: answer {text!r}"
            return None, "trivial_answer", info
        segs.append({"q": q, "verifier": ver, "answer": text})
    hit = heldout.hits(files=data, prompts=[q["message"] for q in design["questions"]])
    if hit:
        info["heldout"] = hit[:5]
        return None, "hidden_heldout", info
    info["answers"] = [s["answer"] for s in segs]
    return {"files": data, "segments": segs}, "", info


async def run_item(item: Mapping, ctx, cfg) -> dict:
    from oellm_autoexp.traces.synth.common import Usage

    from .common import design_loop

    u = Usage()
    heldout = Heldout.load(cfg.heldout)
    fac = facets_of(item)
    it = {**item, "facets": fac}

    async def check(design):
        return await validate(design, item, sandbox_cfg=cfg.sandbox, heldout=heldout)

    _d, v, why, info, _r = await design_loop(ctx, cfg, it, design_prompt(item, fac), parse_design, check, u)
    if v is None:
        return drop_record(GEN, it, [why], usage_tool_format(u), validation=info, source_url=item.get("url"))
    session = dt.build_session(it, v)
    session["family"] = "data_real"
    rec = await solve_session(session, ctx, gen=GEN, env=cfg.env, sandbox_cfg=cfg.sandbox,
                              client_config=cfg.client_config, system=pick(SYSTEM_VARIANTS, item["id"], "system"))
    lang_check(rec, it)
    return finish(rec, it, usage_tool_format(u), validation=info, opening=session["segments"][0]["prompt"][:300],
                  files=info.get("files"), n_segments=len(session["segments"]), source_url=item.get("url"),
                  source=item.get("source"), licence=item.get("licence"), title=item.get("title"))


_ = Any
__all__ = ["run_item", "design_prompt", "parse_design", "validate", "facets_of", "to_csv", "fname_of", "GEN"]
