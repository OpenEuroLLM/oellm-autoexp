"""Multi-hop web QA over the offline web store (Simple English Wikipedia, HF text dump).

    python -m oellm_autoexp.rl.envs.web_multihop --store web.sqlite --out web_multihop.jsonl \\
        --n 600 --seed 0 [--hops 2 3] [--val-frac 0.1]

1. **Relation graph.** One pass over the store extracts typed edges from the lead of every page
   with conservative patterns (the HF dump has no links): film -> director, book -> author,
   song/album -> artist, band -> origin, person -> birthplace, person -> birth year,
   company -> headquarters, place -> containing place/country, country -> capital. The
   object of an edge is linked only if the captured name is exactly the title of a page of the
   expected type (person / place / country, checked on that page's own lead); disambiguation
   pages are skipped.
2. **Chains.** Templates compose 2 or 3 edges ("In which country is the city where the director
   of the film X was born?"). The question names only the first entity.
3. **Checks** (every emitted task): the answer (or an alias) occurs on the final page; neither
   the answer nor an alias (nor a country's demonym) occurs on the first page, so the first page
   alone does not answer it; with ``strict`` (default) it is also absent from every intermediate
   page, so the hop count is real; the answer is not in the question.

Answer check: ``short_answer`` with ``match: contains`` (gold tokens inside a short prediction,
<= 3 extra tokens: "Cincinnati, Ohio" for "Cincinnati"), aliases from the title (disambiguation
suffix dropped) and a country alias table.

Difficulty knobs (recorded per task in ``difficulty``): ``hops`` (2/3), ``first_page_chars``
(short pages = obscure entities, harder to recall, BM25-rarer), ``answer_kind``
(place/country/year/capital). Text: Wikipedia, CC BY-SA 4.0 (licence rows in the store).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import re
import sys
from collections import defaultdict
from typing import Iterable, Iterator

from ..rewards.env_answers import normalize

SYSTEM_HINT = ("Use web_search and web_fetch to find the answer; the offline web holds Simple "
               "English Wikipedia. The answer needs facts from more than one page. Give only the "
               "final answer inside <answer></answer> tags.")

COUNTRY_ALIASES = {
    "United States": ["United States of America", "USA", "U.S.", "US", "U.S.A.", "America"],
    "United Kingdom": ["UK", "U.K.", "Great Britain", "Britain"],
    "Soviet Union": ["USSR", "U.S.S.R."],
    "Czech Republic": ["Czechia"],
    "Netherlands": ["Holland", "The Netherlands"],
    "People's Republic of China": ["China", "PRC"],
    "China": ["People's Republic of China", "PRC"],
    "Republic of Ireland": ["Ireland"],
    "South Korea": ["Republic of Korea", "Korea"],
    "North Korea": ["Democratic People's Republic of Korea", "DPRK"],
    "Russia": ["Russian Federation"],
    "United Arab Emirates": ["UAE"],
    "Democratic Republic of the Congo": ["DR Congo", "DRC"],
    # "In which country ...": England / Scotland / Wales / Northern Ireland are countries of
    # the United Kingdom; both answers are accepted
    "England": ["United Kingdom", "UK"], "Scotland": ["United Kingdom", "UK"],
    "Wales": ["United Kingdom", "UK"], "Northern Ireland": ["United Kingdom", "UK"],
}
DEMONYMS = {
    "United States": ["American"], "United Kingdom": ["British"], "England": ["English"],
    "Scotland": ["Scottish"], "Wales": ["Welsh"], "Ireland": ["Irish"],
    "Republic of Ireland": ["Irish"], "France": ["French"], "Germany": ["German"],
    "Italy": ["Italian"], "Spain": ["Spanish"], "Portugal": ["Portuguese"],
    "Netherlands": ["Dutch"], "Belgium": ["Belgian"], "Switzerland": ["Swiss"],
    "Austria": ["Austrian"], "Poland": ["Polish"], "Sweden": ["Swedish"],
    "Norway": ["Norwegian"], "Denmark": ["Danish"], "Finland": ["Finnish"],
    "Russia": ["Russian"], "Soviet Union": ["Soviet"], "Ukraine": ["Ukrainian"],
    "Greece": ["Greek"], "Turkey": ["Turkish"], "Japan": ["Japanese"], "China": ["Chinese"],
    "India": ["Indian"], "Canada": ["Canadian"], "Mexico": ["Mexican"],
    "Brazil": ["Brazilian"], "Argentina": ["Argentine", "Argentinian"],
    "Australia": ["Australian"], "New Zealand": ["New Zealander"], "Hungary": ["Hungarian"],
    "Czech Republic": ["Czech"], "Romania": ["Romanian"], "Croatia": ["Croatian"],
    "Serbia": ["Serbian"], "Egypt": ["Egyptian"], "Nigeria": ["Nigerian"],
    "South Africa": ["South African"], "South Korea": ["South Korean", "Korean"],
    "Israel": ["Israeli"], "Iran": ["Iranian"], "Pakistan": ["Pakistani"],
    "Philippines": ["Filipino"], "Indonesia": ["Indonesian"], "Chile": ["Chilean"],
    "Colombia": ["Colombian"], "Peru": ["Peruvian"], "Cuba": ["Cuban"],
}

LEAD_CHARS = 1500
_NAME_TOK = r"(?:[A-Z][\w'’.-]*|de|da|del|della|di|van|von|der|den|la|le|du|bin|al|of|the)"
NAME = rf"([A-Z][\w'’.-]*(?: +{_NAME_TOK}){{0,5}})"  # spaces only: never across lines
_DISAMBIG = re.compile(r"\b(?:may|can|might) (?:also )?(?:mean|refer to)\b|\b(?:may|can) be:\s|"
                       r"\bis the name of (?:several|many|more than one)\b", re.I)
_PERSON = re.compile(r"\((?:[^()]*?\bborn\b[^()]*?\d{3,4}|[^()]*?\d{3,4}\s*[–-]\s*[^()]*?\d{3,4})[^()]*\)")
_PLACE_NOUN = (r"(?:cit(?:y|ies)|towns?|villages?|municipalit(?:y|ies)|communes?|capitals?|"
               r"suburbs?|boroughs?|states?|provinces?|regions?|count(?:y|ies)|districts?|"
               r"islands?|prefectures?|metropolis|ports?|neighbou?rhoods?|territor(?:y|ies)|"
               r"communit(?:y|ies)|settlements?|hamlets?|parish(?:es)?|cantons?|departments?|"
               r"oblasts?|governorates?|emirates?|republics?|countr(?:y|ies)|nations?|kingdoms?|"
               r"Bundesland|L[aä]nder|metropolitan area|urban area)")
_PLACE = re.compile(rf"\b(?:is|was|are) (?:a|an|the|one of the(?: \d+)?) (?:[\w.()-]+,? ){{0,4}}?"
                    rf"\(?{_PLACE_NOUN}\b|\b(?:is|was) (?:a |an )?(?:[\w-]+ )?(?:place|area|"
                    rf"location) (?:in|on)\b")
_COUNTRY = re.compile(r"\b(?:is|was) (?:a|an|the) (?:[\w-]+,? ){0,4}?(?:country|nation|"
                      r"sovereign state|island country|island nation|kingdom|republic)\b")
_YEAR = re.compile(r"\b(\d{3,4})\b")

# (relation, source-lead regex, object type). Patterns run on the lead of the source page; the
# first sentence must mention the source kind (film / book / ...).
RELATIONS: list[tuple[str, re.Pattern, str]] = [
    ("director", re.compile(rf"\b(?:film|movie)\b[^.]{{0,150}}?\bdirected by {NAME}"), "person"),
    ("author", re.compile(rf"\b(?:novel|book|play|poem|novella|short story|comic)\b[^.]{{0,100}}?"
                          rf"\b(?:written )?by {NAME}"), "person"),
    ("artist", re.compile(rf"\b(?:song|single|album|EP)\b[^.]{{0,100}}?\b(?:recorded |released |"
                          rf"performed |sung )?by (?:the )?(?:(?:[A-Z][a-z]+|[a-z-]+) ){{0,4}}?"
                          rf"(?:band|singer|rapper|group|duo|musician|singer-songwriter|"
                          rf"artist|DJ) {NAME}"), "person|band"),
    ("artist", re.compile(rf"\b(?:song|single|album)\b[^.]{{0,100}}?\b(?:recorded |released |"
                          rf"performed |sung )?by {NAME}"), "person|band"),
    ("origin", re.compile(rf"\b(?:band|group|duo|trio)\b[^.]{{0,80}}?\b(?:from|formed in) "
                          rf"{NAME}"), "place"),
    ("birthplace", re.compile(rf"\bborn\b(?:(?!\b(?:raised|grew|lived|moved|died|educated|"
                              rf"studied|worked|and|but|near)\b)[^.;]){{0,80}}?\bin {NAME}"),
     "place"),
    ("hq", re.compile(rf"\b(?:company|corporation|business|manufacturer|airline|bank|retailer|"
                      rf"brand|firm|conglomerate)\b[^.]{{0,100}}?\b(?:based|headquartered|"
                      rf"headquarters is|headquarters are) in {NAME}"), "place"),
    ("located", re.compile(rf"\b(?:is|was) (?:a|an|the) (?:[\w-]+,? ){{0,4}}?"
                           rf"(?:city|town|village|municipality|commune|suburb|borough|port|"
                           rf"county|district|province|state|region|island|prefecture|capital)"
                           rf"\b(?: city)?[^.]{{0,40}}?\b(?:in|of) (?:the )?(?:[a-z]+ )*?"
                           rf"(?:U\.S\. (?:state|territory) of )?{NAME}"),
     "place"),
    ("capital", re.compile(rf"\b(?:[Ii]ts|[Tt]he) capital(?: city)? (?:is|was) {NAME}"), "place"),
]
SOURCE_KIND = {"director": "film", "author": "work", "artist": "recording", "origin": "band",
               "birthplace": "person", "hq": "company", "located": "place", "capital": "country"}


@dataclasses.dataclass
class PageInfo:
    title: str
    url: str
    lead: str
    norm_text: str
    chars: int
    kinds: set


@dataclasses.dataclass
class Graph:
    pages: dict  # title -> PageInfo
    edges: dict  # (title, relation) -> object title
    birth_year: dict  # person title -> year string
    display_count: dict = dataclasses.field(default_factory=dict)  # display title -> pages

    def out(self, title: str, rel: str) -> str | None:
        return self.edges.get((title, rel))


def iter_store(store_path: str) -> Iterator[tuple[str, str, str]]:
    import sqlite3

    conn = sqlite3.connect(f"file:{store_path}?mode=ro&immutable=1", uri=True)
    for title, url, text in conn.execute(
            "SELECT title, url, text FROM pages WHERE status < 400 ORDER BY id"):
        yield title, url, text


def _kinds(lead: str) -> set:
    head = lead[:400]
    sents = re.split(r"(?<=[a-z0-9)])\.\s", lead, maxsplit=2)
    first = sents[0]
    first2 = " ".join(sents[:2])[:400]
    kinds = set()
    if _DISAMBIG.search(head):
        return {"disambiguation"}
    if _PERSON.search(head[:250]):
        kinds.add("person")
    if _COUNTRY.search(first):
        kinds |= {"country", "place"}
    elif _PLACE.search(first) or ("person" not in kinds and _PLACE.search(first2)):
        kinds.add("place")
    if re.search(r"\b(?:band|group|duo|trio)\b", first) and "person" not in kinds:
        kinds.add("band")
    return kinds


_CONNECTORS = {"de", "da", "del", "della", "di", "van", "von", "der", "den", "la", "le", "du",
               "bin", "al", "of", "the"}


def _link(name: str, pages: dict, want: str, after: str = "") -> str | None:
    """The exact title of a page of the wanted type: the whole captured name, or a prefix of it
    that ends before a lowercase connector ("Province of X" may link "Province" only if...
    never: a prefix that stops before another capitalized token is a truncated name). A
    following qualifier (", B" right after the name) is tried as the title "A, B" first."""
    toks = []
    for tok in name.replace("’", "'").split():
        if tok.endswith(".") and len(tok) > 3 and tok not in ("U.S.", "U.K.", "Mrs.", "Ste."):
            toks.append(tok[:-1])  # sentence end: "Cologne. She" -> "Cologne"
            break
        toks.append(tok)
    if not toks:
        return None
    toks[-1] = toks[-1].rstrip(",;:'")
    if toks[-1].endswith(".") and len(toks[-1]) <= 3 and len(toks) == 1:
        return None
    q = re.match(r", +([A-Z][\w'’-]*(?: +[A-Z][\w'’-]*){0,2})", after)
    if q:
        full = f"{' '.join(toks)}, {q.group(1)}"
        info = pages.get(full)
        if info is not None and "disambiguation" not in info.kinds and \
                any(w in info.kinds for w in want.split("|")):
            return full
    for n in range(len(toks), 0, -1):
        if n < len(toks) and toks[n] not in _CONNECTORS:
            continue
        cand = " ".join(toks[:n]).rstrip(".,;:'")
        info = pages.get(cand)
        if info is None or "disambiguation" in info.kinds:
            continue
        if not any(w in info.kinds for w in want.split("|")):
            continue
        if q and "place" in want and n == len(toks):
            # "New Brunswick, New Jersey" must not link the Canadian province: the qualifier
            # has to be named in the candidate page's lead
            if not _in_text(q.group(1), normalize(info.lead)):
                return None
        return cand
    return None


def build_graph(pages_iter: Iterable[tuple[str, str, str]]) -> Graph:
    pages: dict[str, PageInfo] = {}
    for title, url, text in pages_iter:
        if not title or not text:
            continue
        lead = text[:LEAD_CHARS]
        pages[title] = PageInfo(title, url, lead, normalize(text), len(text), _kinds(lead))
    edges: dict = {}
    birth_year: dict = {}
    for title, info in pages.items():
        if "disambiguation" in info.kinds:
            continue
        first = re.split(r"\n", info.lead, maxsplit=1)[0]
        for rel, rx, want in RELATIONS:
            if (title, rel) in edges:
                continue
            if rel == "birthplace" and "person" not in info.kinds:
                continue
            if rel == "origin" and "band" not in info.kinds:
                continue
            if rel in ("located", "capital") and "place" not in info.kinds:
                continue
            if rel == "capital" and "country" not in info.kinds:
                continue
            if rel == "located" and "country" in info.kinds:
                continue
            src = first if rel in ("director", "author", "artist", "origin", "hq", "located") \
                else info.lead
            m = rx.search(src)
            if not m:
                continue
            obj = _link(m.group(1), pages, want, src[m.end(1):m.end(1) + 60])
            if obj and obj != title:
                edges[(title, rel)] = obj
        if "person" in info.kinds:
            m = _PERSON.search(info.lead[:250])
            y = _YEAR.search(m.group(0)) if m else None
            if y:
                birth_year[title] = y.group(1)
    display_count: dict = defaultdict(int)
    for t in pages:
        display_count[display_title(t)] += 1
    return Graph(pages, edges, birth_year, dict(display_count))


def display_title(title: str) -> str:
    return re.sub(r"\s*\([^)]*\)$", "", title).strip()


def answer_aliases(title: str) -> list[str]:
    out = [title, display_title(title)]
    if "," in title:
        out.append(title.split(",")[0].strip())
    out += COUNTRY_ALIASES.get(title, [])
    seen, res = set(), []
    for a in out:
        if a and normalize(a) not in seen:
            seen.add(normalize(a))
            res.append(a)
    return res


def _in_text(phrase: str, norm_text: str) -> bool:
    p = normalize(phrase)
    return bool(p) and re.search(rf"(?:^| ){re.escape(p)}(?: |$)", norm_text) is not None


# Templates: (name, relation path, final ("title" | "year"), answer kind, question format).
# The format gets {x} = the first entity (display title, with a year / kind descriptor when the
# display title is ambiguous). Relation "country" walks "located" edges (1-3) up to a country.
TEMPLATES = [
    ("director_birthplace", ["director", "birthplace"], "title", "place",
     "Where was the director of {x} born? Answer with the place name."),
    ("director_birthyear", ["director"], "year", "year",
     "In which year was the director of {x} born?"),
    ("director_birth_country", ["director", "birthplace", "country"], "title", "country",
     "In which country was the director of {x} born?"),
    ("author_birthplace", ["author", "birthplace"], "title", "place",
     "Where was the author of {x} born? Answer with the place name."),
    ("author_birthyear", ["author"], "year", "year",
     "In which year was the author of {x} born?"),
    ("author_birth_country", ["author", "birthplace", "country"], "title", "country",
     "In which country was the author of {x} born?"),
    ("director_age", ["director"], "age", "age",
     "How old was the director of {x} in the year the film came out? Compute it as the "
     "film's release year minus the director's birth year."),
    ("author_age", ["author"], "age", "age",
     "How old was the author of {x} in the year it was published or first performed? Compute "
     "it as that year minus the author's birth year."),
    ("artist_age", ["artist"], "age", "age",
     "How old was the musician who recorded {x} in the year it came out? Compute it as the "
     "release year minus the musician's birth year."),
    ("artist_birthplace", ["artist", "birthplace"], "title", "place",
     "Where was the singer or musician who recorded {x} born? Answer with the place name."),
    ("artist_origin", ["artist", "origin"], "title", "place",
     "Which place does the band that recorded {x} come from?"),
    ("artist_birthyear", ["artist"], "year", "year",
     "In which year was the musician who recorded {x} born?"),
    ("artist_birth_country", ["artist", "birthplace", "country"], "title", "country",
     "In which country was the singer or musician who recorded {x} born?"),
    ("person_birth_country", ["birthplace", "country"], "title", "country",
     "In which country was {x} born?"),
    ("person_birth_capital", ["birthplace", "country", "capital"], "title", "capital",
     "What is the capital of the country in which {x} was born?"),
    ("hq_country", ["hq", "country"], "title", "country",
     "In which country is the city where {x} has its headquarters?"),
    ("hq_capital", ["hq", "country", "capital"], "title", "capital",
     "What is the capital of the country where {x} has its headquarters?"),
    ("city_capital", ["country", "capital"], "title", "capital",
     "What is the capital of the country in which {x} lies?"),
    ("band_origin_country", ["origin", "country"], "title", "country",
     "From which country does the band {x} come?"),
]
KIND_WORD = {"director": "film", "author": "work", "artist": "recording", "hq": "company",
             "origin": "band", "country": "place", "birthplace": "person"}


def _country_walk(graph: Graph, start: str, seen: list[str]) -> list[str] | None:
    nodes, cur = [], start
    for _ in range(3):
        cur = graph.out(cur, "located")
        if cur is None or cur in seen or cur in nodes:
            return None
        nodes.append(cur)
        if "country" in graph.pages[cur].kinds:
            return nodes
    return None


def _chain(graph: Graph, start: str, path: list[str]) -> list[str] | None:
    nodes = [start]
    for rel in path:
        if rel == "country":
            if "country" in graph.pages[nodes[-1]].kinds:
                return None
            up = _country_walk(graph, nodes[-1], nodes)
            if up is None:
                return None
            nodes += up
            continue
        nxt = graph.out(nodes[-1], rel)
        if nxt is None or nxt in nodes:
            return None
        nodes.append(nxt)
    return nodes


def first_year(lead: str) -> str | None:
    m = re.search(r"\b(1[5-9]\d\d|20[0-2]\d)\b", lead.split("\n", 1)[0][:300])
    return m.group(1) if m else None


def describe(graph: Graph, title: str, rel: str) -> str | None:
    """How the question names the first entity: the display title, prefixed by its kind
    ("the film X") and, when another page shares the display title, the year from its first
    sentence ("the 1996 film X"); None if still ambiguous."""
    x = display_title(title)
    info = graph.pages[title]
    first = info.lead.split("\n", 1)[0][:300]
    kind = KIND_WORD.get(rel, "")
    pattern = {"film": r"\b(film|movie)\b",
               "work": r"\b(novel|book|play|poem|novella|short story|comic)\b",
               "recording": r"\b(song|single|album|EP)\b"}.get(kind)
    if pattern:
        found = re.findall(pattern, first)  # leftmost: "a song from the album X" is a song
        if len(found) > 1 and found[0] == "comic":
            found = found[1:]  # "a comic play"
        kind = found[0].replace("movie", "film") if found else ""
    elif kind not in ("company", "band"):
        kind = ""
    if graph.display_count.get(x, 0) > 1:
        y = first_year(first)
        if y is None or not kind:
            return None
        return f"the {y} {kind} {x}"
    return f"the {kind} {x}" if kind else x


def make_task(graph: Graph, template: tuple, start: str, strict: bool = True) -> dict | None:
    """One task from a chain start, or None if a check fails.

    For a title answer the fact "n[k-1] -> answer" is stated on page n[k-1], so the policy reads
    n[0..k-1]; for a birth-year answer it also reads the person's page n[k]."""
    name, path, final, kind, fmt = template
    nodes = _chain(graph, start, path)
    if nodes is None:
        return None
    if final in ("year", "age"):
        answer = graph.birth_year.get(nodes[-1])
        if answer is None:
            return None
        aliases, read = [answer], nodes
        if final == "age":  # both operands are checked; the answer itself is computed
            work_year = first_year(graph.pages[start].lead)
            if work_year is None or not 10 <= int(work_year) - int(answer) <= 100:
                return None
            if _in_text(answer, graph.pages[start].norm_text) or \
                    not _in_text(answer, graph.pages[nodes[-1]].norm_text):
                return None
            x = describe(graph, start, path[0])
            if x is None:
                return None
            question = fmt.format(x=x)
            question = question[0].upper() + question[1:]
            return {
                "prompt": f"{question}\n\n{SYSTEM_HINT}",
                "tools": ["web"],
                "verifier": {"type": "numeric", "value": int(work_year) - int(answer),
                             "abs_tol": 0},
                "evidence": [{"title": t, "url": graph.pages[t].url} for t in read],
                "web_seeds": {"urls": [graph.pages[t].url for t in read]},
                "template": name,
                "difficulty": {"hops": len(read), "first_page_chars": graph.pages[start].chars,
                               "answer_kind": kind},
                "answer": str(int(work_year) - int(answer)),
                "operands": {"work_year": work_year, "birth_year": answer},
            }
    else:
        answer = nodes[-1]
        aliases, read = answer_aliases(answer), nodes[:-1]
    blockers = list(aliases) + DEMONYMS.get(answer, [])
    if any(_in_text(b, graph.pages[read[0]].norm_text) for b in blockers):
        return None  # the first page alone would answer it
    # hops = pages up to the first one that names the answer (strict: the answer must be
    # named there and nowhere earlier, which the loop guarantees)
    for i, t in enumerate(read[1:], 1):
        if any(_in_text(a, graph.pages[t].norm_text) for a in aliases):
            read = read[:i + 1]
            break
    else:
        return None
    if strict and any(_in_text(b, graph.pages[t].norm_text) for t in read[1:-1] for b in
                      DEMONYMS.get(answer, [])):
        return None  # an intermediate page already implies the country
    if len(read) < 2:
        return None
    pages = [graph.pages[t] for t in read]
    x = describe(graph, start, path[0])
    if x is None:
        return None
    question = fmt.format(x=x)
    question = question[0].upper() + question[1:]
    if any(_in_text(a, normalize(question)) for a in aliases):
        return None
    return {
        "prompt": f"{question}\n\n{SYSTEM_HINT}",
        "tools": ["web"],
        "verifier": {"type": "short_answer", "answers": aliases, "match": "contains",
                     "max_extra_tokens": 3},
        "evidence": [{"title": t, "url": graph.pages[t].url} for t in read],
        "web_seeds": {"urls": [graph.pages[t].url for t in read]},
        "template": name,
        "difficulty": {"hops": len(read), "first_page_chars": pages[0].chars,
                       "answer_kind": kind},
        "answer": answer,
    }


def generate(graph: Graph, n: int, seed: int = 0, hops: Iterable[int] = (2, 3),
             strict: bool = True, max_per_template: int | None = None,
             max_per_answer: int = 3) -> list[dict]:
    """Round-robin over templates (balanced), random start entities, at most
    ``max_per_answer`` tasks per answer (no "United States" flood)."""
    rng = random.Random(seed)
    hops = set(hops)
    sources = defaultdict(list)
    for (title, rel) in graph.edges:
        sources[rel].append(title)
    for rel in sources:
        sources[rel].sort()
        rng.shuffle(sources[rel])
    cands: dict[str, list[dict]] = {}
    for tpl in TEMPLATES:
        out = []
        for start in sources.get(tpl[1][0], []):
            task = make_task(graph, tpl, start, strict=strict)
            if task and task["difficulty"]["hops"] in hops:
                out.append(task)
            if max_per_template and len(out) >= max_per_template:
                break
        cands[tpl[0]] = out
    per_answer: dict[str, int] = defaultdict(int)
    tasks, used = [], set()
    while len(tasks) < n and any(cands.values()):
        for name in list(cands):
            if not cands[name]:
                continue
            t = cands[name].pop()
            key = normalize(t["answer"]) if t["difficulty"]["answer_kind"] not in ("year", "age") \
                else f"{t['template']}:{t['answer']}"
            if per_answer[key] >= max_per_answer or t["evidence"][0]["title"] in used:
                continue
            per_answer[key] += 1
            used.add(t["evidence"][0]["title"])
            tasks.append(t)
            if len(tasks) >= n:
                break
    for i, t in enumerate(tasks):
        t["id"] = f"web_multihop/{t['template']}/{seed}/{i}"
    return tasks


def verify_against_store(task: dict, store) -> dict:
    """Re-check a task against a (read-only) PageStore: every evidence page is cached, the
    answer is on the last evidence page and on no earlier one."""
    from ..web.store import PageStore

    st = store if isinstance(store, PageStore) else PageStore(store, readonly=True)
    texts = []
    for ev in task["evidence"]:
        page = st.get(ev["url"])
        if page is None:
            return {"ok": False, "missing": ev["url"]}
        texts.append(normalize(page.text))
    aliases = task["verifier"]["answers"] if "operands" not in task else \
        [task["operands"]["birth_year"]]
    on_final = any(_in_text(a, texts[-1]) for a in aliases)
    on_earlier = [i for i, t in enumerate(texts[:-1]) if any(_in_text(a, t) for a in aliases)]
    return {"ok": on_final and 0 not in on_earlier, "on_final": on_final, "on_earlier": on_earlier}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", required=True, help="finalized web.sqlite")
    ap.add_argument("--out", required=True, help="train jsonl (val next to it with --val-frac)")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hops", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--no-strict", action="store_true")
    ap.add_argument("--val-frac", type=float, default=0.0)
    ap.add_argument("--max-per-answer", type=int, default=3)
    args = ap.parse_args(argv)
    graph = build_graph(iter_store(args.store))
    counts = defaultdict(int)
    for (_, rel) in graph.edges:
        counts[rel] += 1
    print(f"pages {len(graph.pages)}  edges {dict(counts)}  birth years {len(graph.birth_year)}",
          file=sys.stderr)
    tasks = generate(graph, args.n, args.seed, args.hops, strict=not args.no_strict,
                     max_per_answer=args.max_per_answer)
    from ..web.store import PageStore

    st = PageStore(args.store, readonly=True)
    bad = [t["id"] for t in tasks if not verify_against_store(t, st)["ok"]]
    tasks = [t for t in tasks if t["id"] not in set(bad)]
    from . import write_split

    n_train, n_val = write_split(args.out, tasks, args.val_frac, args.seed)
    by_t = defaultdict(int)
    for t in tasks:
        by_t[t["template"]] += 1
    print(json.dumps({"written": n_train, "val": n_val, "dropped_store_check": len(bad),
                      "by_template": by_t}, indent=1), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
