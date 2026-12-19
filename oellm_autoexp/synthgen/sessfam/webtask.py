"""Family 3: research tasks over the offline web store (session_families.md §3.3).

Item facets: a page draw (``page``: a 62-bit number -> the next content page of the store by id), a task kind
(chain / compare / arithmetic / list_filter / verify), a mode (``answer``: web tools only; ``report``: web tools +
an MCP file server in the workspace, the findings must also be written to ``notes/report.md``), a tone, a persona.

Design: the seed page + pages whose titles the seed page mentions (and one more hop) are shown to the teacher (no
thinking needed), who writes a question that needs >= 2 of them, the answer (+ aliases), verbatim evidence quotes per
page and a follow-up question with its own answer + evidence. Validation against the store: every quote occurs in its
page, >= 2 distinct pages, the answer occurs in an evidence page (text answers), the answer is not in the question,
no evidence page is a capeval held-out page (``Heldout.urls``).

Solve: web_search / web_fetch over the same store (and the MCP fs server for ``report``); every answer is checked
(short_answer / numeric; report: fs_state on notes/report.md).
"""

from __future__ import annotations

import functools
import re
import sqlite3
from typing import Mapping

from .common import (Heldout, drop_record, finish, norm_ws, parse_json_tag, pick, solve_session, usage_tool_format)

GEN = "sess_web"

KIND_DESC = {
    "chain": "a multi-hop question: it names one entity, and answering needs a second page reached from the first "
             "(e.g. the founding year of the company that makes X)",
    "compare": "a comparison of two entities described on two different pages (which one is older / larger / came "
               "first ...); the answer is the name of one of them",
    "arithmetic": "a number computed from facts on two pages (e.g. years between two events, a difference or sum of "
                  "two quantities)",
    "list_filter": "among several related entities on different pages, the one that meets a condition",
    "verify": "the user states a claim that combines facts from two pages but gets one value wrong; the answer is the "
              "correct value",
}

DESIGN = """You write a research task for testing an AI assistant that can search and read an offline copy of \
an encyclopedia. Use ONLY facts stated in the pages below.

Task kind: {kind_desc}.
The user: {persona}. Tone: {tone}.

Pages:
{pages}

Return one JSON object inside <task></task>:
{{"question": "<the user's message, natural, in their voice; it must not mention page ids>",
  "answer": "<the short final answer>", "answer_type": "text" | "number", "decimals": <int, numbers only>,
  "aliases": ["<other acceptable forms of the answer>"],
  "evidence": [{{"page": "P1", "quote": "<an exact, verbatim fragment of that page (8-30 words) that supports a step>"}}, ...],
  "follow_up": {{"question": "<a natural follow-up message about a related fact from these pages>",
                "answer": "...", "answer_type": "text" | "number", "decimals": <int>, "aliases": [...],
                "evidence": [...]}}}}
Rules: the main question needs at least two different pages; quotes are copied exactly from the page text; the
answer is not contained in the question; the user does not say which pages to read; numbers in answers are plain
numbers (no units). If the pages do not allow such a task, return <task>{{"skip": true}}</task>."""

ANSWER_TAIL = " Put only the short final answer inside <answer></answer> tags."
NUMBER_TAIL = " Put only the final number (no units, no words) inside <answer></answer> tags."
REPORT_TAIL = (" Also save a short write-up with the answer and the page titles you used as notes/report.md (use the "
               "notes file tools).")


@functools.lru_cache(maxsize=4)
def _conn(path: str) -> sqlite3.Connection:
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


@functools.lru_cache(maxsize=4)
def _max_id(path: str) -> int:
    return int(_conn(path).execute("SELECT max(id) FROM pages").fetchone()[0] or 0)


def _ok_page(row, min_chars: int) -> bool:
    t = row["text"] or ""
    return (row["status"] == 200 and len(t) >= min_chars and "may refer to" not in t[:300]
            and not (row["title"] or "").lower().startswith(("list of", "category:"))
            and not _DATEISH.match(row["title"] or ""))


def seed_page(path: str, draw: int, min_chars: int = 600) -> dict | None:
    c, top = _conn(path), _max_id(path)
    if top <= 0:
        return None
    start = draw % top + 1
    for lo, hi in ((start, top + 1), (1, start)):
        for row in c.execute("SELECT id, url, title, text, status FROM pages WHERE id >= ? AND id < ? ORDER BY id "
                             "LIMIT 400", (lo, hi)):
            if _ok_page(row, min_chars):
                return dict(row)
    return None


_NAME = re.compile(r"\b([A-Z][\w'-]*(?:\s+(?:(?:of|the|de|la|von|van|der|du|and)\s+)?[A-Z][\w'-]*){0,4})")
_DATEISH = re.compile(r"^(?:January|February|March|April|May|June|July|August|September|October|November|December|"
                      r"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)(?:\s+\d+)?$|^\d+(?:s| BC)?$")


def by_title(path: str, title: str, min_chars: int) -> dict | None:
    """The page whose title is exactly ``title`` (FTS on the title column; the pages table has no title index)."""
    q = '"' + title.replace('"', " ") + '"'
    try:
        rows = _conn(path).execute(
            "SELECT p.id, p.url, p.title, p.text, p.status FROM pages_fts f JOIN pages p ON p.id = f.rowid "
            "WHERE pages_fts MATCH ? LIMIT 8", (f"title : {q}",)).fetchall()
    except sqlite3.OperationalError:
        return None
    for row in rows:
        if row["title"] == title and _ok_page(row, min_chars):
            return dict(row)
    return None


def linked(path: str, page: Mapping, k: int, min_chars: int, seen: set) -> list[dict]:
    """Pages whose exact title is a capitalized phrase of ``page`` (the HF dump has no link table)."""
    out = []
    names = []
    for m in _NAME.finditer(page["text"][:6000]):
        n = re.sub(r"^(?:The|A|An|In|On|At|It|He|She|They|This)\s+", "", m.group(1).strip(" .,'-"))
        if not n:
            continue
        for cand in (n, " ".join(n.split()[:3]), " ".join(n.split()[:2]), n.split()[0]):
            if len(cand) >= 4 and cand not in names and not _DATEISH.match(cand):
                names.append(cand)
    for n in names:
        if len(out) >= k:
            break
        p = by_title(path, n, min_chars)
        if p is not None and p["url"] not in seen:
            seen.add(p["url"])
            out.append(p)
    return out


def cluster(path: str, draw: int, n_pages: int = 6, min_chars: int = 600) -> list[dict]:
    s = seed_page(path, draw, min_chars)
    if s is None:
        return []
    seen = {s["url"]}
    pages = [s] + linked(path, s, max(1, n_pages // 2 + 1), min_chars, seen)
    for p in list(pages[1:3]):
        if len(pages) >= n_pages:
            break
        pages += linked(path, p, n_pages - len(pages), min_chars, seen)
    return pages[:n_pages]


def design_prompt(item: Mapping, pages: list[dict], page_chars: int) -> str:
    f = item["facets"]
    shown = "\n\n".join(f"[P{i + 1}] {p['title']}\n{p['text'][:page_chars]}" for i, p in enumerate(pages))
    from .common import lang_design_note

    return DESIGN.format(kind_desc=KIND_DESC[f["kind"]], persona=f["persona"], tone=f["tone"], pages=shown) + \
        lang_design_note(f, LANG_NOTE_WEB)


LANG_NOTE_WEB = ("\n\nLanguage: the user writes in {lang}. Write the question and the follow-up question in {lang}; "
                 "evidence quotes stay verbatim in the language of the pages; answers and aliases may be given in "
                 "{lang} and in the pages' language.")


def quote_in(quote: str, text: str) -> bool:
    """A quote occurs in the page: punctuation- / case- / accent-insensitive; parts around an ellipsis each occur
    (>= 4 words); else a contiguous run of >= 85 % of its words occurs."""
    from oellm_autoexp.rl.rewards.env_answers import normalize

    page = f" {normalize(text)} "
    parts = [normalize(x) for x in re.split(r"\.\.\.|\u2026|\[\.\.\.\]", quote) if normalize(x)]
    if parts and all(len(x.split()) >= 4 or len(parts) == 1 for x in parts) and all(f" {x} " in page for x in parts):
        return True
    words = normalize(quote).split()
    need = max(4, int(len(words) * 0.85 + 0.999))
    for i in range(0, len(words) - need + 1):
        if f" {' '.join(words[i:i + need])} " in page:
            return True
    return False


def _check_qa(q: Mapping, pages: list[dict], heldout: Heldout, need_pages: int) -> tuple[dict | None, str]:
    from oellm_autoexp.rl.rewards.env_answers import normalize

    if not isinstance(q, Mapping):
        return None, "design_invalid:qa"
    question, answer = str(q.get("question") or "").strip(), str(q.get("answer") or "").strip()
    typ = str(q.get("answer_type") or "text")
    if not question or not answer or len(answer) > 80 or typ not in ("text", "number"):
        return None, "design_invalid:qa"
    used, urls = set(), []
    for e in q.get("evidence") or []:
        if not isinstance(e, Mapping):
            return None, "design_invalid:evidence"
        m = re.fullmatch(r"P(\d+)", str(e.get("page") or "").strip())
        quote = norm_ws(str(e.get("quote") or ""))
        if not m or not (1 <= int(m.group(1)) <= len(pages)) or len(quote.split()) < 4:
            return None, "design_invalid:evidence"
        p = pages[int(m.group(1)) - 1]
        if not quote_in(quote, p["text"]):
            return None, f"no_agreement:quote:P{m.group(1)}"
        used.add(int(m.group(1)))
        urls.append(p["url"])
    if len(used) < need_pages:
        return None, "trivial_single_page"
    golds = [answer] + [str(a) for a in (q.get("aliases") or []) if str(a).strip()][:6]
    if any(normalize(g) and f" {normalize(g)} " in f" {normalize(question)} " for g in golds):
        return None, "trivial_answer_in_question"
    if typ == "number":
        try:
            v = float(answer.replace(",", ""))
        except ValueError:
            return None, "design_invalid:number"
        d = q.get("decimals")
        d = int(d) if isinstance(d, (int, float)) and 0 <= int(d) <= 4 else 0
        ver = {"type": "numeric", "value": v, "abs_tol": 0.5 * 10 ** (-d) if d else 0.5}
    else:
        texts = " ".join(normalize(pages[i - 1]["text"]) for i in used)
        if not any(normalize(g) and normalize(g) in texts for g in golds):
            return None, "no_agreement:answer_not_in_pages"
        ver = {"type": "short_answer", "answers": golds, "match": "contains", "max_extra_tokens": 3}
    hit = heldout.hits(urls=urls, prompts=[question])
    if hit:
        return None, "hidden_heldout"
    return {"question": question, "verifier": ver, "answer": answer, "urls": urls}, ""


def validate(task: Mapping, pages: list[dict], heldout: Heldout) -> tuple[list[dict] | None, str]:
    if not isinstance(task, Mapping) or task.get("skip"):
        return None, "no_task"
    main, why = _check_qa(task, pages, heldout, 2)
    if main is None:
        return None, why
    out = [main]
    fu, _why = _check_qa(task.get("follow_up") or {}, pages, heldout, 1)
    if fu is not None and norm_ws(fu["question"]) != norm_ws(main["question"]):
        out.append(fu)
    return out, ""


def report_hook(sandbox_cfg: Mapping | None):
    """wrap_toolset hook: an MCP fs server (rl/mcp_servers/fs_server.py) rooted in the episode workspace, sandboxed."""

    def hook(toolset, ctx):
        from oellm_autoexp.rl.mcp import MCPError, MCPPool
        from oellm_autoexp.rl.sandbox import shared_sandbox
        from oellm_autoexp.rl.tools import Tool, ToolError

        import oellm_autoexp.rl.mcp_servers.fs_server as fs_server

        sb = ctx.sandbox or shared_sandbox(dict(sandbox_cfg or {}))
        # the server file is placed in the workspace and started by a RELATIVE path: rl/mcp.py stages "-m" servers
        # at their host path, which does not exist inside bwrap (the workspace is mounted at /workspace there)
        stage = ctx.workspace.root / ".mcp"
        stage.mkdir(exist_ok=True)
        (stage / "notes.py").write_text(open(fs_server.__file__).read())
        spec = [{"name": "notes", "command": ["python3", ".mcp/notes.py", "--root", "."]}]
        pool = MCPPool(spec, sandbox=sb, workspace=ctx.workspace).start()
        toolset.resources.append(pool)
        for exposed, (_server, tspec) in pool.tools.items():
            def fn(c, args, name=exposed):
                try:
                    res = pool.call(name, args)
                except MCPError as exc:
                    raise ToolError(str(exc)) from exc
                if res.get("is_error"):
                    raise ToolError(res["text"])
                return res["text"]
            toolset.tools[exposed] = Tool(exposed, tspec.description, tspec.input_schema, fn)
        if not pool.tools:
            raise RuntimeError(f"MCP notes server did not start: {pool.errors}")
        return toolset

    return hook


@functools.lru_cache(maxsize=2)
def web_backend(path: str):
    from oellm_autoexp.rl.tools.web import LocalWebBackend

    return LocalWebBackend(path)


def build_session(item: Mapping, qas: list[dict]) -> dict:
    report = item["facets"].get("mode") == "report"
    segs = []
    for i, qa in enumerate(qas):
        tail = NUMBER_TAIL if qa["verifier"]["type"] == "numeric" else ANSWER_TAIL
        prompt = qa["question"].rstrip() + tail + (REPORT_TAIL if report and i == 0 else "")
        ver = qa["verifier"]
        if report and i == 0:
            fs = {"type": "fs_state", "files": {"notes/report.md": {"regex": "(?i)" + re.escape(qa["answer"])}}}
            ver = {"type": "composite", "require_all": True, "parts": [qa["verifier"], fs]}
        segs.append({"prompt": prompt, "verifier": ver, "must_keep": ["<answer>"]})
    return {"id": item["id"], "family": "web_task", "tools": ["web"], "workspace": {"files": {}},
            "segments": segs, "meta": {"answers": [q["answer"] for q in qas], "urls": [q["urls"] for q in qas]}}


async def run_item(item: Mapping, ctx, cfg) -> dict:
    from oellm_autoexp.traces.synth.common import Usage

    from .common import design_loop

    u = Usage()
    store = cfg.web_store
    pages = cluster(store, int(item["facets"]["page"]), cfg.cluster_pages, cfg.min_page_chars)
    if len(pages) < 2:
        return drop_record(GEN, item, ["no_task:cluster"], {}, pages=[p["url"] for p in pages])
    heldout = Heldout.load(cfg.heldout)

    def parse(text):
        task = parse_json_tag(text, "task")
        return (task, "") if isinstance(task, Mapping) else (None, "design_invalid:json")

    async def check(task):
        qas, why = validate(task, pages, heldout)
        return qas, why, {}

    _t, qas, why, info, _r = await design_loop(ctx, cfg, item, design_prompt(item, pages, cfg.page_chars), parse,
                                               check, u)
    if qas is None:
        return drop_record(GEN, item, [why], usage_tool_format(u), pages=[p["url"] for p in pages], validation=info)
    session = build_session(item, qas)
    hook = report_hook(cfg.sandbox) if item["facets"].get("mode") == "report" else None
    system = pick(SYSTEMS, item["id"], "system")
    rec = await solve_session(session, ctx, gen=GEN, env=cfg.env, sandbox_cfg=cfg.sandbox, web=web_backend(store),
                              client_config=cfg.client_config, wrap_toolset=hook, system=system,
                              if_turns=getattr(cfg, "if_turns", None), plan_key=str(item["id"]),
                              lang=(item.get("facets") or {}).get("lang"))
    from .common import lang_check

    lang_check(rec, item)
    return finish(rec, item, usage_tool_format(u), opening=session["segments"][0]["prompt"][:300],
                  pages=[p["url"] for p in pages], evidence_urls=session["meta"]["urls"], validation=info,
                  n_segments=len(session["segments"]), seed_url=pages[0]["url"])


SYSTEMS = (
    "You are a research assistant with tools to search and read an offline encyclopedia. Look things up instead of "
    "relying on memory, check facts across pages, and give short final answers in <answer></answer> tags.",
    "You answer questions by searching an offline reference library (web_search, web_fetch). Read the relevant "
    "pages before answering. Put the final answer in <answer></answer> tags.",
    "You are a fact-checking assistant. Use the search and fetch tools to find and verify information; cite what "
    "you found briefly. Final answers go in <answer></answer> tags.",
)

__all__ = ["run_item", "cluster", "design_prompt", "validate", "build_session", "report_hook", "GEN"]
