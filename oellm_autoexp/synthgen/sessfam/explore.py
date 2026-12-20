"""Families 6 / 7: context gathering in a repository / a document collection (session_families.md §3.6).

The capability: the user asks about something that only specific files of a LARGE workspace contain ("where do we
configure the webhook retries?", "which document states the Q3 decision and who approved it?"), so the assistant
has to search (ls / grep / glob / read) before it can answer. User decision 2026-12-18: follow-up-style prompts are
fine when the context exists -- here it exists in the workspace ("the config we changed last sprint").

Design (teacher, thinking off): ``generate.py`` (stdlib only, seeded) writes a realistic workspace of hundreds of
files -- ``sess_explore_code``: a repository (source, tests, configs, docs, CI, migrations, several languages);
``sess_explore_docs``: an organisation's documents (memos, meeting notes, e-mails, reports, specs, CSVs) -- with the
answer facts in ordinary places and near-miss distractors; plus 2-3 questions in the user's voice with
``facts`` (short strings a correct answer must contain verbatim) and ``evidence`` (the files that hold them).
Docs collections also get ``library_docs`` real documents (FinePDFs-Edu text, ``doc_corpus``) under library-like
folders; the designer sees two excerpts and is asked for at least one question from them (an EXTRACTED needle;
enforced only with ``require_library_question`` -- the 12-18 probe dropped 3 designs that ignored it).

Validation (sandbox): deterministic generation, >= ``min_files`` files (facet), size limits, every fact verbatim in
one of its evidence files, at least one fact per question in <= max(``needle_max_files``, ``needle_max_share`` x
files) files of the workspace (a needle, not common knowledge of the repo), no fact / evidence path in the message, no top-level README evidence,
held-out file / prompt signatures (capeval), excluded corpus doc ids.

Solve: fs + exec tools, one user turn per question, each checked by the ``explore_facts`` verifier (all facts in the
reply, compared as normalized token sequences: case, markdown, punctuation, digit grouping ignored; facts <= 8
words).
Process checks on the finished trace: a discovery call (list_dir / glob / grep / find / ls) in the first turn
(else ``no_exploration``), and every question's needle facts must have appeared in a tool result of this or an
earlier turn before the answer (else ``answered_without_reading``: the teacher guessed or knew); more than
``max_calls_per_question`` calls in a turn = ``search_budget``. Efficiency stats (calls per question, discovery /
read calls, calls until the first needle hit, tool-output characters) are in ``meta.search``; with ``samples`` > 1
the kept sample with the fewest tool calls is selected (the others count in the cost).
"""

from __future__ import annotations

import functools
import glob as _glob
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from oellm_autoexp.traces.schema import stable_hash

from .common import (SYSTEM_VARIANTS, Heldout, drop_record, exec_files, finish, merge_usage, norm_ws, parse_files,
                     parse_json_tag, pick, solve_session, usage_tool_format)

GEN_CODE = "sess_explore_code"
GEN_DOCS = "sess_explore_docs"
GEN = GEN_CODE      # SessionFamilyGenerator.stem default; the docs generator overrides

MAX_TOTAL = 4_000_000
MAX_FILE = 400_000

COMMON_RULES = """
Write exactly these parts:

1. <file name="generate.py"> ... </file>
   A Python 3 script (standard library only) that writes the whole workspace into the current directory. It reads
   an integer seed from sys.argv[1] and uses only random.Random(seed) for randomness (no time / uuid / hash
   randomization; fixed dates), so the same seed always produces identical files. Most files may come from loops
   over components / months / people with varied, plausible content (real-looking text and code, never lorem
   ipsum), but write the files that hold the answers by hand with realistic surrounding content. Put the answer
   facts in ordinary places, NOT in a top-level README, and add plausible near-misses (similar names, other values
   for other components or periods, older superseded versions) so that guessing or reading one obvious file fails.
   At least {min_files} files in total (aim for {target_files}), together under 3 MB; print nothing; never write
   generate.py itself.

2. <questions>[{{"id": "q1", "message": "<the user's message>", "facts": ["<exact string>", ...],
                 "evidence": ["<workspace-relative path>", ...]}}, ...]</questions>
   - message: written by the user described above, in their own voice. The user knows the content exists but not
     where it is, and refers to it the way a colleague would ({reference_style}). The first message asks about
     something in the workspace; later messages are natural follow-ups in the same conversation. A message never
     contains its facts or the evidence paths, and asks so that a correct answer states the facts (e.g. "which
     file, and what is the value?", "who approved it and when?").
   - facts: 1-3 short strings a correct answer must contain verbatim: an identifier, a path, a value with its unit,
     a version, a name, a date, an amount, exactly as written in the evidence file. Each fact occurs verbatim in an
     evidence file; at least one fact per question occurs in at most two files of the whole workspace. At least 3
     characters each; no bare small numbers or common words.
   - evidence: the workspace-relative path(s) of the file(s) that contain the facts.
"""

DESIGN_CODE = """You design a realistic code-exploration task. An AI assistant will later get ONLY a software \
repository in its workspace (tools: list_dir, read_file, grep, glob, a shell) and must answer the user's questions. \
The answers are only in specific files of a large repository, so the assistant has to search before answering.

Facets:
- Project: {project}, about {topic} ({domain})
- Stack: {stack}
- The user: {persona}
- Question kinds to choose from: {questions}
- Number of questions: {n}
- Repository: a realistic tree for this project -- source packages, tests, configuration (yaml / toml / ini / \
env), docs (docs/, ADRs, CHANGELOG), scripts, CI files, fixtures, migrations -- with {target_files} files.
""" + COMMON_RULES

DESIGN_DOCS = """You design a realistic document-search task. An AI assistant will later get ONLY a shared \
folder of documents in its workspace (tools: list_dir, read_file, grep, glob, a shell) and must answer the user's \
questions. The answers are only in specific documents of a large collection, so the assistant has to search first.

Facets:
- Organisation: {org}, working on {topic} ({domain})
- Collection: {collection}; file formats: plain-text e-mails (.eml / .txt with headers), Markdown notes and \
reports, CSV tables, JSON exports, meeting minutes, specs -- organised in folders by team / year / project
- The user: {persona}
- Question kinds to choose from: {questions}
- Number of questions: {n}
{library}""" + COMMON_RULES

LIBRARY = """- The folder also contains {k} reference documents (real texts that WE place there; do not write them, \
and do not write other files under their folders). Two of them, with their paths:
{excerpts}
  At least one question must be answered from one of these two documents (facts copied verbatim from the \
excerpt shown, evidence = its path), asked the way a colleague would ("the training handout on ... in the \
library").
"""

LIBRARY_DIRS = ("library", "reference", "shared/reading", "archive/handouts", "training_material")


# ------------------------------------------------------------------------------------------------ design


def design_prompt(it: Mapping, library: Sequence[Mapping] = ()) -> str:
    f = it["facets"]
    common = dict(persona=f["persona"], questions="; ".join(f["questions"]), n=f["n_questions"],
                  min_files=f["min_files"], target_files=f["target_files"], reference_style=f["reference_style"],
                  domain=f["domain"], topic=f["topic"])
    if it["family"] == "explore_code":
        return DESIGN_CODE.format(project=f["project"], stack=f["stack"], **common)
    lib = ""
    if library:
        ex = "\n".join(f"  --- {d['path']} ---\n  " + d["text"][:1500].replace("\n", "\n  ") for d in library[:2])
        lib = LIBRARY.format(k=len(library), excerpts=ex)
    return DESIGN_DOCS.format(org=f["org"], collection=f["collection"], library=lib, **common)


def parse_design(text: str) -> tuple[dict | None, str]:
    files = parse_files(text)
    qs = parse_json_tag(text, "questions")
    if "generate.py" not in files:
        return None, "design_invalid:files"
    if not isinstance(qs, list) or not (2 <= len(qs) <= 5):
        return None, "design_invalid:questions"
    out = []
    for i, q in enumerate(qs):
        if not isinstance(q, dict) or not str(q.get("message") or "").strip():
            return None, "design_invalid:question"
        facts = [str(x).strip() for x in q.get("facts") or [] if str(x).strip()]
        ev = [norm_path(str(x)) for x in q.get("evidence") or [] if str(x).strip()]
        if not facts or not ev or len(facts) > 4:
            return None, "design_invalid:facts"
        out.append({"id": str(q.get("id") or f"q{i + 1}"), "message": str(q["message"]).strip(), "facts": facts,
                    "evidence": ev})
    return {"generate": files["generate.py"], "questions": out}, ""


def norm_path(p: str) -> str:
    p = p.strip().strip("`").strip()
    for pre in ("/workspace/", "workspace/", "./"):
        if p.startswith(pre):
            p = p[len(pre):]
    return p.lstrip("/")


def ws_relpath(p: str) -> bool:
    """A safe workspace path; dot files / dirs (.github/CODEOWNERS, .env.example) are allowed here, except the
    sandbox's own (.tmp, .sandbox) and .git."""
    if not p or p.startswith(("/", "~")) or "\\" in p:
        return False
    parts = Path(p).parts
    return all(x not in ("..", ".", "", ".tmp", ".sandbox", ".git", "__pycache__") for x in parts)


_DIGIT_SEP = re.compile(r"(?<=\d)[,.' \u00a0\u202f](?=\d{3}(?!\d))")
_TOK = re.compile(r"[^\W_]+", re.UNICODE)


def fact_norm(text: str) -> str:
    """Case-folded alphanumeric tokens joined by single spaces, digit-group separators removed: "**3,150 GBP**" ->
    "3150 gbp", "Rabies!vaccination!record" (PDF extraction) -> "rabies vaccination record", "`a/b.yaml`" ->
    "a b yaml". Used for the answer check AND the occurrence counts of the validation."""
    t = _DIGIT_SEP.sub("", text or "")
    return " ".join(_TOK.findall(t.casefold()))


def has_fact(text_norm: str, fact: str) -> bool:
    f = fact_norm(fact)
    return bool(f) and f" {f} " in f" {text_norm} "


def facts_verifier(visible: str, spec: Mapping) -> tuple[float, dict]:
    """``{"type": "explore_facts", "facts": [...]}``: every fact in the reply (normalized tokens, so markdown, case,
    punctuation and digit grouping do not matter). Registered in rl.rewards.VERIFIERS."""
    v = fact_norm(visible)
    missing = [f for f in spec.get("facts") or [] if not has_fact(v, f)]
    info = {"missing": len(missing)}
    if missing:
        info["feedback"] = f"The answer lacks {len(missing)} of the {len(spec.get('facts') or [])} required details."
    return float(not missing), info


def register_verifiers() -> None:
    from oellm_autoexp.rl.rewards import VERIFIERS, register_verifier

    if "explore_facts" not in VERIFIERS:
        register_verifier("explore_facts", facts_verifier)


register_verifiers()

MAX_FACT_CHARS = 60
MAX_FACT_WORDS = 8


def weak_fact(f: str) -> bool:
    s = f.strip()
    return len(s) < 3 or bool(re.fullmatch(r"[-+]?\d{1,2}", s)) or s.casefold() in {
        "yes", "no", "true", "false", "none", "null", "the", "and"}


def _text(b) -> str | None:
    if b is None:
        return None
    if isinstance(b, str):
        return b
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return None


# ------------------------------------------------------------------------------------------------ library docs


@functools.lru_cache(maxsize=4)
def _corpus_index(pattern: str, max_docs: int) -> tuple[tuple[str, int], ...]:
    """(file, byte offset) of the first ``max_docs`` jsonl lines of the corpus (one pass, cached per process)."""
    out: list[tuple[str, int]] = []
    for f in sorted(_glob.glob(os.path.expandvars(pattern))):
        with open(f, "rb") as fh:
            pos = 0
            for line in fh:
                if line.strip():
                    out.append((f, pos))
                    if len(out) >= max_docs:
                        return tuple(out)
                pos += len(line)
    return tuple(out)


@functools.lru_cache(maxsize=4)
def _excluded(pattern: str | None) -> frozenset:
    ids: set = set()
    for f in sorted(_glob.glob(os.path.expandvars(pattern))) if pattern else []:
        for line in Path(f).read_text().splitlines():
            line = line.strip()
            if line:
                ids.add(str(json.loads(line).get("id")) if line.startswith("{") else line)
    return frozenset(ids)


def _slug(text: str, n: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")
    return (s[:n].rstrip("_") or "document")


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n\n", 0, max_chars)
    return text[: cut if cut > max_chars // 2 else max_chars].rstrip() + "\n"


def library_docs(item_id: str, k: int, corpus: str | None, *, max_docs: int = 200000, max_chars: int = 12000,
                 exclude: str | None = None) -> list[dict]:
    """``k`` corpus documents for an item (hash of the item id), as workspace files ``{path, text, id}``."""
    if not corpus or k <= 0:
        return []
    idx = _corpus_index(corpus, max_docs)
    if not idx:
        return []
    bad = _excluded(exclude)
    out, used_paths, seen = [], set(), set()
    for j in range(k * 4):
        if len(out) >= k:
            break
        f, off = idx[stable_hash(item_id, "lib", j) % len(idx)]
        if (f, off) in seen:
            continue
        seen.add((f, off))
        with open(f, "rb") as fh:
            fh.seek(off)
            d = json.loads(fh.readline())
        did = str(d.get("id") or f"{Path(f).name}:{off}")
        text = str(d.get("text") or "")
        if did in bad or len(text) < 500:
            continue
        title = next((ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 8), did)[:80]
        folder = LIBRARY_DIRS[stable_hash(item_id, "libdir", j) % len(LIBRARY_DIRS)]
        path = f"{folder}/{_slug(title)}.txt"
        n = 2
        while path in used_paths:
            path = f"{folder}/{_slug(title)}_{n}.txt"
            n += 1
        used_paths.add(path)
        out.append({"path": path, "text": _truncate(text, max_chars), "id": did})
    return out


# ------------------------------------------------------------------------------------------------ validation


def occurrences(fact: str, texts: Mapping[str, str]) -> list[str]:
    """Files whose normalized text (``fact_norm``) contains the normalized fact as a token sequence."""
    f = fact_norm(fact)
    return [p for p, t in texts.items() if f and f" {f} " in t]


async def validate(design: Mapping, seed: int, *, sandbox_cfg: Mapping | None, heldout: Heldout,
                   min_files: int, library: Sequence[Mapping] = (), needle_max_files: int = 2,
                   needle_max_share: float = 0.03, require_library: bool = False, timeout: float = 120.0) -> tuple[dict | None, str, dict]:
    gen = {"generate.py": design["generate"]}
    script = f"python3 -B generate.py {seed} >/dev/null && rm -f generate.py"
    r1 = await exec_files(gen, script, sandbox_cfg=sandbox_cfg, timeout=timeout, include_hidden=True)
    info: dict = {"gen_rc": r1.returncode}
    if not r1.ok:
        info["stderr"] = r1.stderr[-600:]
        return None, "solution_failed:generate", info
    files = {k: v for k, v in r1.files.items() if k != "generate.py"}
    if any(v is None or len(v) > MAX_FILE for v in files.values()) or sum(len(v) for v in files.values()) > MAX_TOTAL:
        info["bytes"] = sum(len(v or b"") for v in files.values())
        return None, "design_invalid:size", info
    if not all(ws_relpath(k) for k in files):
        return None, "design_invalid:paths", info
    r2 = await exec_files(gen, script, sandbox_cfg=sandbox_cfg, timeout=timeout, include_hidden=True)
    if {k: v for k, v in r2.files.items() if k != "generate.py"} != files:
        return None, "design_invalid:nondeterministic", info
    for d in library:
        files[d["path"]] = d["text"].encode("utf-8")
    texts = {k: _text(v) for k, v in files.items()}
    if any(t is None for t in texts.values()):
        return None, "design_invalid:binary", info
    info["n_files"] = len(files)
    if len(files) < min_files:
        info["few_files"] = info["log"] = f"generate.py wrote {len(files)} files, the workspace needs >= {min_files}"
        return None, "design_invalid:few_files", info
    low = {k: " " + fact_norm(t) + " " for k, t in texts.items()}
    # a needle: in <= max(needle_max_files, share x files) files (a date / name in 4 of 141 documents still needs a
    # search; the 12-18 probe dropped such designs at a flat limit of 2)
    limit = max(int(needle_max_files), int(needle_max_share * len(files)))
    info["needle_limit"] = limit
    segs, needles = [], []
    for q in design["questions"]:
        msg = norm_ws(q["message"])
        long = [f for f in q["facts"] if len(f) > MAX_FACT_CHARS or len(f.split()) > MAX_FACT_WORDS]
        if long:
            info["log"] = (f"{q['id']}: facts must be SHORT exact strings (a name, value, date, id, path; <= "
                           f"{MAX_FACT_WORDS} words), not sentences: {long[:2]}")
            return None, "design_invalid:long_fact", info
        if any(weak_fact(f) for f in q["facts"]):
            info["weak"] = q["facts"]
            info["log"] = f"{q['id']}: facts must be >= 3 characters, not bare 1-2 digit numbers or yes / no: {q['facts']}"
            return None, "design_invalid:weak_fact", info
        missing = [e for e in q["evidence"] if e not in files]
        if missing:
            info["missing_evidence"] = missing[:5]
            info["log"] = f"{q['id']}: evidence paths that generate.py does not write: {missing[:5]}"
            return None, "no_agreement:evidence_missing", info
        counts = {}
        for f in q["facts"]:
            occ = occurrences(f, low)
            fp = norm_path(f)
            # "where is X configured?" -> the path (or the file name) itself is a fact
            named = [e for e in q["evidence"] if e == fp or e.endswith("/" + fp)]
            if named:
                occ = sorted(set(occ) | set(named) | {k for k in files if k == fp or k.endswith("/" + fp)})
            if not set(occ) & set(q["evidence"]):
                info["fact_not_in_evidence"] = f
                ev = q["evidence"][0]
                info["log"] = (f"{q['id']}: fact {f!r} does not occur verbatim in its evidence files {q['evidence']}. "
                               f"Copy facts exactly from the files generate.py writes (values that the script draws "
                               f"at random cannot be facts). Start of {ev} as generated:\n" + texts[ev][:1500])
                return None, "no_agreement:fact_not_in_evidence", info
            counts[f] = len(occ)
            if has_fact(fact_norm(q["message"]), f):
                info["trivial"] = f"{q['id']}: fact {f!r} in the message"
                return None, "trivial_answer_in_question", info
        if min(counts.values()) > limit:
            info["trivial"] = f"{q['id']}: every fact occurs in > {limit} files ({counts}); at least one fact must " \
                              "be specific to the evidence files"
            return None, "trivial_common_facts", info
        for e in q["evidence"]:
            if norm_ws(e) in msg or ("/" in e and norm_ws(e.rsplit("/", 1)[-1]) in msg):
                info["trivial"] = f"{q['id']}: evidence path {e!r} in the message"
                return None, "trivial_path_in_question", info
        if all(e in ("README.md", "README.txt", "README") for e in q["evidence"]):
            info["trivial"] = f"{q['id']}: answered by the top-level README"
            return None, "trivial_readme", info
        needle = [f for f, c in counts.items() if c <= limit]
        needles.append(needle)
        segs.append({"q": q, "verifier": {"type": "explore_facts", "facts": q["facts"]},
                     "needles": needle, "fact_files": counts})
    lib_q = [q["id"] for q in design["questions"] if set(q["evidence"]) & {d["path"] for d in library}]
    info["library_questions"] = lib_q
    if library and require_library and not lib_q:
        info["evidence"] = [q["evidence"] for q in design["questions"]]
        info["log"] = ("no question is answered from the reference documents shown (" +
                       ", ".join(d["path"] for d in library[:2]) + "); at least one question must use a fact copied "
                       "verbatim from one of these excerpts, with that path as evidence")
        return None, "no_task:library", info
    hit = heldout.hits(files={k: v for k, v in files.items() if not any(k == d["path"] for d in library)},
                       prompts=[q["message"] for q in design["questions"]])
    if hit:
        info["heldout"] = hit[:5]
        return None, "hidden_heldout", info
    info.update(bytes=sum(len(v) for v in files.values()), needles=needles,
                evidence=[q["evidence"] for q in design["questions"]],
                library=[d["id"] for d in library], dirs=len({k.rsplit("/", 1)[0] for k in files if "/" in k}))
    return {"files": files, "segments": segs}, "", info


# ------------------------------------------------------------------------------------------------ process checks

DISCOVERY_TOOLS = {"list_dir", "glob", "grep"}
_DISCOVERY_CMD = re.compile(r"(?<![\w-])(ls|find|grep|rg|tree|fd|ag|locate)(?![\w-])|os\.walk|os\.listdir|glob\.|"
                            r"Path\([^)]*\)\.(?:rglob|glob|iterdir)")
READ_TOOLS = {"read_file"}


def _calls(content: str) -> list[tuple[str, dict]]:
    from oellm_autoexp.rl.episode import parse_tool_calls

    calls, _vis, _closed = parse_tool_calls(content or "", max_calls=64)
    return [(c.name or "", c.arguments if isinstance(c.arguments, dict) else {}) for c in calls if c.name]


def search_stats(conv: Sequence[Mapping], segs: Sequence[Mapping]) -> dict:
    """Per question: tool calls, discovery / read calls, files read, calls until the first needle hit, whether the
    needles appeared in a tool result before the answer (this or an earlier turn)."""
    turns: list[dict] = []
    cur = None
    for m in conv:
        if m["role"] == "user":
            cur = {"calls": [], "results": []}
            turns.append(cur)
        elif cur is not None and m["role"] == "assistant":
            calls = _calls(m.get("content") or "")
            cur["calls"] += calls
            # a path the assistant opened counts as seen (path facts: "where is X configured?")
            cur["results"] += [fact_norm(str(a.get("path") or "")) for n, a in calls if n in READ_TOOLS]
        elif cur is not None and m["role"] == "tool":
            cur["results"].append(fact_norm(m.get("content") or ""))
    seen_text = ""
    out = []
    for i, t in enumerate(turns[: len(segs)]):
        needles = [" " + fact_norm(f) + " " for f in segs[i].get("needles") or []]
        n_disc = sum(1 for n, a in t["calls"] if n in DISCOVERY_TOOLS or (
            n in ("bash", "python") and _DISCOVERY_CMD.search(str(a.get("command") or a.get("code") or ""))))
        reads = sorted({norm_path(str(a.get("path") or "")) for n, a in t["calls"] if n in READ_TOOLS})
        first_hit = None
        acc = seen_text
        for k, r in enumerate(t["results"]):
            acc += " \n " + r + " "
            if first_hit is None and needles and all(nd in acc for nd in needles):
                first_hit = k + 1
        seen_text = acc
        ev = set(segs[i]["q"]["evidence"]) if segs[i].get("q") else set()
        out.append({"calls": len(t["calls"]), "discovery": n_disc, "reads": len(reads),
                    "evidence_read": bool(ev & set(reads)), "needles_seen": all(nd in seen_text for nd in needles),
                    "calls_to_needle": first_hit,
                    "tool_chars": sum(len(r) for r in t["results"]), "results": len(t["results"])})
    return {"per_question": out, "calls": sum(q["calls"] for q in out),
            "discovery": sum(q["discovery"] for q in out)}


def process_problems(stats: Mapping, max_calls_per_question: int) -> list[str]:
    qs = stats.get("per_question") or []
    p = []
    if qs and qs[0]["discovery"] == 0:
        p.append("no_exploration")
    if any(not q["needles_seen"] for q in qs):
        p.append("answered_without_reading")
    if max_calls_per_question and any(q["calls"] > max_calls_per_question for q in qs):
        p.append("search_budget")
    return p


# ------------------------------------------------------------------------------------------------ session


def build_session(item: Mapping, v: Mapping, gen: str, k: int = 0) -> dict:
    segs = [{"prompt": s["q"]["message"], "verifier": s["verifier"]} for s in v["segments"]]
    sid = str(item["id"]) + (f"#s{k}" if k else "")
    return {"id": sid, "family": item["family"], "tools": ["fs", "exec"], "workspace": {"files": v["files"]},
            "segments": segs, "meta": {"facts": [s["q"]["facts"] for s in v["segments"]]}}


def _completion(rec: Mapping) -> int:
    return int(((rec.get("usage") or {}).get("assistant") or {}).get("completion_tokens", 0))


async def run_item(item: Mapping, ctx, cfg) -> dict:
    from oellm_autoexp.traces.synth.common import Usage

    from .common import design_loop

    gen = GEN_CODE if item["family"] == "explore_code" else GEN_DOCS
    u = Usage()
    heldout = Heldout.load(cfg.heldout)
    seed = int(ctx.seed) % 100000 + 11
    f = item["facets"]
    lib = library_docs(str(item["id"]), int(f.get("library_docs") or 0), getattr(cfg, "doc_corpus", None),
                       max_docs=int(getattr(cfg, "corpus_max_docs", 200000)),
                       max_chars=int(getattr(cfg, "doc_max_chars", 12000)),
                       exclude=getattr(cfg, "exclude_doc_ids", None)) if gen == GEN_DOCS else []

    async def check(design):
        return await validate(design, seed, sandbox_cfg=cfg.sandbox, heldout=heldout,
                              min_files=int(f["min_files"]), library=lib,
                              needle_max_files=int(cfg.needle_max_files),
                              needle_max_share=float(cfg.needle_max_share),
                              require_library=bool(cfg.require_library_question))

    _d, v, why, info, _r = await design_loop(ctx, cfg, item, design_prompt(item, lib), parse_design, check, u)
    if v is None:
        return drop_record(gen, item, [why], usage_tool_format(u), validation=info)
    system = pick(SYSTEM_VARIANTS, item["id"], "system")
    recs = []
    for k in range(max(1, int(cfg.samples))):
        rec = await solve_session(build_session(item, v, gen, k), ctx, gen=gen, env=cfg.env, sandbox_cfg=cfg.sandbox,
                                  client_config=cfg.client_config, system=system,
                                  if_turns=getattr(cfg, "if_turns", None), plan_key=str(item["id"]),
                                  lang=(item.get("facets") or {}).get("lang"), noise_variant=k)
        st = search_stats(rec.get("conversation") or [], v["segments"]) if rec.get("conversation") else {}
        if rec.get("keep") and st:
            extra = process_problems(st, int(cfg.max_calls_per_question))
            if extra:
                rec["keep"] = False
                rec["drop_reasons"] = list(rec.get("drop_reasons") or []) + extra
        rec.setdefault("meta", {})["search"] = st
        recs.append(rec)
    kept = [r for r in recs if r.get("keep")]
    best = min(kept, key=lambda r: (r["meta"]["search"].get("calls", 0), _completion(r))) if kept else recs[0]
    samples = [{"keep": bool(r.get("keep")), "calls": (r["meta"].get("search") or {}).get("calls"),
                "drop": r.get("drop_reasons"), "completion": _completion(r)} for r in recs]
    usage: dict = {}
    for r in recs:
        merge_usage(usage, r.get("usage") or {})
    best["usage"] = usage
    best["item_id"] = str(item["id"])
    return finish(best, item, usage_tool_format(u), validation=info, samples=samples, selected=recs.index(best),
                  opening=v["segments"][0]["q"]["message"][:300], n_files=info.get("n_files"),
                  n_segments=len(v["segments"]))


__all__ = ["run_item", "design_prompt", "parse_design", "validate", "library_docs", "search_stats",
           "process_problems", "build_session", "GEN_CODE", "GEN_DOCS", "norm_path", "weak_fact"]
_ = Any
